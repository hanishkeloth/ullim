"""Build two-part training clips: the end of clip A, a short pause, then clip B, same voice.

    python build_pairs.py --work /local/work/v1 --extra /extra --out /local/pairs \
        --emilia 40000 --seed 1

Why (measured 2026-11-24): the training loader cuts one utterance at a word boundary inside its
first five seconds; audio before the cut is the voice sample, audio after it is the target. So
the model only learns to carry on in the middle of a sentence, while in use it always has to
start a sentence right after the voice sample. First-two-syllable errors are 16% of our Korean
error spots where an even spread gives 6%. A two-part clip has exactly one boundary, the pause
between A and B, so the target is a whole sentence from its first sound and its text is exact:
no forced alignment is involved.

Sources, all with open licences:
  emilia   same-speaker pairs from the Korean training manifest (real spontaneous speech)
  zeroth   neighbouring clips of Zeroth-Korean train (real read speech, CC BY 4.0); the manifest
           has no speaker field, so a pair is kept only when a speaker model says same voice
  synth    teacher-made clips (Qwen3-TTS, Apache 2.0) that passed the recognition check, paired
           within one voice: loanwords and mixed Korean-English sentences

Writes <out>/<id>.flac (24 kHz mono) and <work>/pairs.jsonl in the loader's manifest format.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, os.getcwd())   # run from the base repo, for training.dataloader

RATE = 24000
A_MAX_SEC = 4.5      # the loader takes a cut only if the first part ends inside its 5 s window
A_MIN_SEC = 1.5
B_MIN_SEC, B_MAX_SEC = 1.5, 15.0
FADE = int(0.01 * RATE)


def load(path: str, start: float, dur: float) -> np.ndarray:
    from training.dataloader import _load_window
    return np.asarray(_load_window(path, start, dur, RATE), dtype=np.float32).reshape(-1)


def fade(x: np.ndarray, head: bool, tail: bool) -> np.ndarray:
    x = x.copy()
    n = min(FADE, len(x) // 2)
    if head:
        x[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    if tail:
        x[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return x


def make_one(job: dict) -> dict | None:
    """Write one two-part clip; returns its manifest row, or None when a part is unusable."""
    try:
        a_dur = min(job["a_dur"], A_MAX_SEC)
        a = load(job["a_path"], job["a_start"] + job["a_dur"] - a_dur, a_dur)
        b = load(job["b_path"], job["b_start"], job["b_dur"])
        if len(a) < A_MIN_SEC * RATE or len(b) < B_MIN_SEC * RATE:
            return None
        gap = np.zeros(int(job["gap"] * RATE), dtype=np.float32)
        wav = np.concatenate([fade(a, True, True), gap, fade(b, True, True)])
        path = str(Path(job["out"]) / f"{job['id']}.flac")
        sf.write(path, wav, RATE)
        a_end, b_start, total = len(a) / RATE, (len(a) + len(gap)) / RATE, len(wav) / RATE
        return {"id": job["id"], "path": path, "duration": round(total, 3), "transcript": job["b_text"],
                "speaker": job["speaker"], "start": 0.0, "source": job["source"],
                "words": [{"word": job["a_text"] or "아", "start": 0.0, "end": round(a_end, 3)},
                          {"word": job["b_text"], "start": round(b_start, 3), "end": round(total, 3)}]}
    except Exception as e:
        return {"error": f"{job['id']}: {type(e).__name__}: {e}"}


def job(pid: str, source: str, speaker: str, a: dict, b: dict, out: str, rng: random.Random) -> dict:
    return {"id": pid, "source": source, "speaker": speaker, "out": out, "gap": rng.uniform(0.12, 0.35),
            "a_path": a["path"], "a_start": a.get("start", 0.0), "a_dur": a["duration"], "a_text": a["text"],
            "b_path": b["path"], "b_start": b.get("start", 0.0), "b_dur": b["duration"], "b_text": b["text"]}


def emilia_jobs(work: str, n: int, out: str, rng: random.Random) -> list[dict]:
    by_speaker = defaultdict(list)
    with open(f"{work}/train.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not d["path"].startswith("/local/ko/") or not d.get("speaker"):
                continue
            by_speaker[d["speaker"]].append({"path": d["path"], "start": float(d.get("start", 0.0)),
                                             "duration": float(d["duration"]), "text": d["transcript"]})
    speakers = [s for s, rows in by_speaker.items() if len(rows) >= 2]
    rng.shuffle(speakers)
    jobs = []
    for s in speakers:                         # at most two pairs per speaker: many voices
        rows = by_speaker[s]
        rng.shuffle(rows)
        for a, b in list(zip(rows[0::2], rows[1::2]))[:2]:
            if a["duration"] >= A_MIN_SEC and B_MIN_SEC <= b["duration"] <= B_MAX_SEC:
                jobs.append(job(f"pe_{len(jobs):06d}", "emilia", s, a, b, out, rng))
        if len(jobs) >= n:
            break
    return jobs[:n]


def durations(paths: list[str]) -> list[float]:
    out = []
    for p in paths:
        try:
            out.append(sf.info(p).duration)
        except Exception:
            out.append(0.0)
    return out


def synth_jobs(extra: str, out: str, rng: random.Random) -> list[dict]:
    by_voice = defaultdict(list)
    for name in ("synth_mono_v1", "synth_cs_v1"):
        for line in open(f"{extra}/{name}/manifest.kept.jsonl", encoding="utf-8"):
            d = json.loads(line)
            by_voice[d["meta"]["voice_id"]].append(
                {"path": d["audio"].replace("/data/", f"{extra}/", 1), "text": d["text"]})
    jobs = []
    for voice, rows in by_voice.items():
        for r, dur in zip(rows, durations([r["path"] for r in rows])):
            r["duration"] = dur
        rows = [r for r in rows if r["duration"] >= A_MIN_SEC]
        for b in rows:
            a = rng.choice(rows)
            if a is not b and b["duration"] <= B_MAX_SEC:
                jobs.append(job(f"ps_{len(jobs):06d}", "synth", f"synth_{voice}", a, b, out, rng))
    return jobs


def zeroth_jobs(extra: str, out: str, rng: random.Random, threshold: float) -> list[dict]:
    import torch
    import torchaudio
    from transformers import AutoFeatureExtractor, WavLMForXVector
    rows = []
    for line in open(f"{extra}/zeroth_train/manifest.full.jsonl", encoding="utf-8"):
        d = json.loads(line)
        rows.append({"id": d["id"], "path": d["audio"].replace("/data/", f"{extra}/", 1), "text": d["text"]})
    for r, dur in zip(rows, durations([r["path"] for r in rows])):
        r["duration"] = dur
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()
    emb = []
    for s in range(0, len(rows), 64):
        wavs = []
        for r in rows[s:s + 64]:
            try:
                w, sr = sf.read(r["path"], dtype="float32", always_2d=True)
                w = torch.from_numpy(w.mean(axis=1)[: sr * 5])
                wavs.append(torchaudio.functional.resample(w, sr, 16000).numpy() if sr != 16000 else w.numpy())
            except Exception:
                wavs.append(np.zeros(16000, dtype=np.float32))
        x = fe(wavs, sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            emb.append(torch.nn.functional.normalize(sv(**x).embeddings, dim=-1).cpu())
        if s % 6400 == 0:
            print(f"zeroth voices {s}/{len(rows)}", flush=True)
    emb = torch.cat(emb)
    sim = (emb[:-1] * emb[1:]).sum(-1).tolist()          # each clip against the one before it
    jobs, rejected = [], 0
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        if sim[i - 1] < threshold:
            rejected += 1
            continue
        if a["duration"] >= A_MIN_SEC and B_MIN_SEC <= b["duration"] <= B_MAX_SEC:
            jobs.append(job(f"pz_{len(jobs):06d}", "zeroth", f"zeroth_{i:05d}", a, b, out, rng))
    print(f"zeroth: {len(jobs)} pairs kept, {rejected} neighbours rejected as a different voice "
          f"(similarity under {threshold})", flush=True)
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--emilia", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--same-voice", type=float, default=0.86)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = emilia_jobs(a.work, a.emilia, a.out, rng)
    print(f"emilia: {len(jobs)} pairs planned", flush=True)
    s = synth_jobs(a.extra, a.out, rng)
    print(f"synth: {len(s)} pairs planned", flush=True)
    jobs += s
    jobs += zeroth_jobs(a.extra, a.out, rng, a.same_voice)
    rows, errors, hours = [], 0, defaultdict(float)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(make_one, jobs, chunksize=64), 1):
            if r is None:
                continue
            if "error" in r:
                errors += 1
                if errors <= 5:
                    print(r["error"], flush=True)
                continue
            rows.append(r)
            hours[r["source"]] += r["duration"] / 3600
            if i % 10000 == 0:
                print(f"written {i}/{len(jobs)}", flush=True)
    rng.shuffle(rows)
    with open(f"{a.work}/pairs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"rows": len(rows), "errors": errors, "hours": {k: round(v, 1) for k, v in hours.items()}}
    Path(f"{a.work}/pairs.summary.json").write_text(json.dumps(summary))
    print("PAIRS", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
