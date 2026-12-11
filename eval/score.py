"""Score a folder of generated clips. One scorer for every system, ours and rivals.

    python score.py --items cv3ko.items.jsonl --wav-dir DIR --lang ko --out scores.json

A clip for item i is DIR/<i as 4 digits>_*.wav (the base eval script's naming) or DIR/<utt>.wav.
Reported: accuracy (Korean CER without spaces, or English WER) from Whisper large-v3 with the
language fixed; speaker similarity to the voice prompt (WavLM x-vector cosine); UTMOS; pitch
spread in semitones and speaking rate as naturalness indicators. A missing clip counts as a
fully wrong item.
"""
import argparse
import glob
import json
import os
import statistics
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ko_norm  # noqa: E402
import ko_pron  # noqa: E402


def load16k(path: str) -> np.ndarray:
    import soundfile as sf
    import torchaudio
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav.numpy()


def find_clip(wav_dir: str, item: dict) -> str | None:
    hits = glob.glob(os.path.join(wav_dir, f"{item['index']:04d}_*.wav"))
    if hits:
        return hits[0]
    p = os.path.join(wav_dir, f"{item['utt']}.wav")
    return p if os.path.exists(p) else None


def pitch_stats(wav16k: np.ndarray) -> tuple[float, float] | None:
    """(spread of pitch in semitones, share of voiced frames)."""
    import parselmouth
    snd = parselmouth.Sound(wav16k.astype("float64"), sampling_frequency=16000)
    f0 = snd.to_pitch(time_step=0.01, pitch_floor=65, pitch_ceiling=500).selected_array["frequency"]
    voiced = f0[f0 > 0]
    if len(voiced) < 10:
        return None
    semis = 12 * np.log2(voiced / np.median(voiced))
    return float(np.std(semis)), float(len(voiced) / len(f0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--lang", choices=["ko", "en"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pad-ms", type=int, default=0,
                    help="silence added before and after each clip for the recognizer only")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    clips = [find_clip(a.wav_dir, it) for it in items]
    have = [(it, c) for it, c in zip(items, clips) if c]
    print(f"{len(have)}/{len(items)} clips found", flush=True)

    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=dev,
                   torch_dtype=torch.float16 if dev == "cuda" else torch.float32)
    lang = {"ko": "korean", "en": "english"}[a.lang]
    wavs = {it["index"]: load16k(c) for it, c in have}
    hyp: dict[int, str] = {}
    order = [it["index"] for it, _ in have]
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]
        pad = np.zeros(int(16 * a.pad_ms), dtype=np.float32)
        outs = asr([{"array": np.concatenate([pad, wavs[i], pad]), "sampling_rate": 16000} for i in idx],
                   batch_size=len(idx),
                   return_timestamps=True, generate_kwargs={"language": lang, "task": "transcribe"})
        for i, o in zip(idx, outs):
            hyp[i] = o["text"].strip()

    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()

    def embed(w: np.ndarray) -> torch.Tensor:
        x = fe([w], sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            return sv(**x).embeddings[0]

    utmos = None
    try:
        from utmos_pytorch import UTMOSScoreTorch
        utmos = UTMOSScoreTorch(device=dev)
    except Exception as e:  # scoring continues without it
        print("UTMOS unavailable:", e, flush=True)

    if a.lang == "en":
        import jiwer
        from whisper_normalizer.english import EnglishTextNormalizer
        en_norm = EnglishTextNormalizer()

    rows, pairs = [], []
    for it in items:
        i = it["index"]
        rec = {"index": i, "utt": it["utt"], "ref": it["text"], "hyp": hyp.get(i, ""),
               "missing": int(i not in wavs)}
        if i in wavs:
            w = wavs[i]
            rec["sec"] = round(len(w) / 16000, 2)
            rec["sim"] = float(torch.nn.functional.cosine_similarity(
                embed(w), embed(load16k(it["prompt"])), dim=0))
            if utmos is not None:
                with torch.no_grad():
                    rec["utmos"] = float(utmos.score(torch.from_numpy(w)[None, None].to(dev)))
            ps = pitch_stats(w)
            if ps:
                rec["pitch_sd_semitones"], rec["voiced_share"] = round(ps[0], 3), round(ps[1], 3)
            units = len(ko_norm.normalize(it["text"]).replace(" ", "")) if a.lang == "ko" \
                else len(it["text"].split())
            rec["rate_units_per_sec"] = round(units / max(rec["sec"], 0.1), 2)
        if a.lang == "ko":
            r = ko_norm.normalize(rec["ref"]).replace(" ", "")
            h = ko_norm.normalize(rec["hyp"]).replace(" ", "")
        else:
            r, h = en_norm(rec["ref"]), en_norm(rec["hyp"])
        rec["ref_norm"], rec["hyp_norm"] = r, h
        pairs.append((r, h))
        rows.append(rec)

    refs = [r for r, _ in pairs if r]
    hyps = [h if h else "∅" for r, h in pairs if r]
    if a.lang == "ko":
        import jiwer
        err = jiwer.cer(refs, hyps)
        metric = "cer_no_space"
    else:
        err = jiwer.wer(refs, hyps)
        metric = "wer"

    extra = {"pad_ms": a.pad_ms} if a.pad_ms else {}
    if a.lang == "ko":   # the same comparison by pronunciation instead of spelling (ko_pron.py)
        keys = [(ko_pron.key(r), ko_pron.key(h)) for r, h in pairs if r]
        extra["cer_pron"] = round(100 * sum(ko_pron.edit_distance(r, h) for r, h in keys)
                                  / max(1, sum(len(r) for r, _ in keys)), 3)

    def mean(key: str) -> float | None:
        v = [r[key] for r in rows if key in r]
        return round(statistics.mean(v), 4) if v else None

    summary = {"system": a.system, "lang": a.lang, "items": len(items), "missing": len(items) - len(have),
               metric: round(100 * err, 3), **extra, "sim": mean("sim"), "utmos": mean("utmos"),
               "pitch_sd_semitones": mean("pitch_sd_semitones"),
               "rate_units_per_sec": mean("rate_units_per_sec"), "mean_sec": mean("sec"),
               "asr": "openai/whisper-large-v3", "normaliser": "ko_norm v1" if a.lang == "ko" else "whisper english"}
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
