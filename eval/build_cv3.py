"""Build a test set from CV3-Eval in the layout the base eval script reads.

    python build_cv3.py zero_shot_ko cv3ko /local/eval [limit] [fe]

With "fe" the target text in the .lst goes through the text front end (frontend.py); the
reference text in items.jsonl stays as written, so scoring is always against the original.

Writes  <root>/<name>/<name>-000000.flac ...   voice prompts
        <root>/<name>.lst                       id0 \t dur \t prompt text \t id1 \t dur \t target text
        <root>/<name>.items.jsonl               one row per item, same order as the .lst
The reference for speaker similarity is the prompt itself (id1 == id0), as in CV3-Eval.
"""
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

from frontend import normalise


def clean(t: str) -> str:
    return " ".join((t or "").replace("\t", " ").split())


def main(split: str, name: str, root: str, limit: int = 0, fe: bool = False) -> None:
    assert "-" not in name, "the base script splits ids on '-'"
    path = hf_hub_download("yuekai/CV3-Eval", f"data/{split}-00000-of-00001.parquet",
                           repo_type="dataset")
    rows = pq.read_table(path).to_pylist()
    if limit:
        rows = rows[:limit]
    out = Path(root)
    (out / name).mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.lst", "w", encoding="utf-8") as lst, \
            open(out / f"{name}.items.jsonl", "w", encoding="utf-8") as items:
        for i, r in enumerate(rows):
            utt = f"{name}-{i:06d}"
            wav, sr = sf.read(io.BytesIO(r["prompt_audio"]["bytes"]), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            dst = out / name / f"{utt}.flac"
            sf.write(dst, wav, sr)
            dur = len(wav) / sr
            text, ptext = clean(r["target_text"]), clean(r["prompt_text"])
            spoken = clean(normalise(text)) if fe else text
            lst.write(f"{utt}\t{dur:.2f}\t{ptext}\t{utt}\t{dur:.2f}\t{spoken}\n")
            items.write(json.dumps({"index": i, "utt": utt, "source_id": r["id"], "text": text,
                                    "spoken": spoken,
                                    "prompt": str(dst), "prompt_text": ptext,
                                    "prompt_sec": round(dur, 2)}, ensure_ascii=False) + "\n")
    print(f"{split}: {len(rows)} items -> {out / name}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0,
         len(sys.argv) > 5 and sys.argv[5] == "fe")
