"""Generate a test set with a commercial speech API, for scoring with score.py.

    python gen_vendor.py --vendor gemini --model gemini-3.8-flash-tts --voice Kore \
        --items cv3ko.items.jsonl --out DIR [--limit 5]

Preset voices only: no voice sample of a real person is sent to a vendor. The clips are for
measurement and are never training data. The key is read from the environment and never printed.
Writes DIR/<index as 4 digits>_<utt>.wav (24 kHz mono) and DIR/../timing.json.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def key_from_env(*hints: str) -> str:
    for name, value in os.environ.items():
        if value and any(h in name.upper() for h in hints) and "KEY" in name.upper():
            return value
    sys.exit(f"no API key in the environment for {hints}")


def post(url: str, headers: dict, body: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def biggest_data(node) -> str:
    """The longest string under a "data" key anywhere in the response: the audio."""
    best = ""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "data" and isinstance(v, str) and len(v) > len(best):
                best = v
            else:
                c = biggest_data(v)
                best = c if len(c) > len(best) else best
    elif isinstance(node, list):
        for v in node:
            c = biggest_data(v)
            best = c if len(c) > len(best) else best
    return best


def shape(node, depth: int = 0) -> str:
    if depth > 4:
        return "..."
    if isinstance(node, dict):
        return "{" + ", ".join(f"{k}: {shape(v, depth + 1)}" for k, v in list(node.items())[:12]) + "}"
    if isinstance(node, list):
        return "[" + (shape(node[0], depth + 1) if node else "") + f" x{len(node)}]"
    return f"str({len(node)})" if isinstance(node, str) else type(node).__name__


def gemini(text: str, model: str, voice: str, key: str) -> bytes:
    out = post("https://generativelanguage.googleapis.com/v1beta/interactions", {"x-goog-api-key": key},
               {"model": model, "input": [{"type": "user_input", "content": [{"type": "text", "text": text}]}],
                "response_format": {"type": "audio"}, "generation_config": {"speech_config": [{"voice": voice}]}})
    data = biggest_data(out)
    if len(data) < 2000:
        raise RuntimeError("no audio in response: " + shape(out))
    return base64.b64decode(data)


VENDORS = {"gemini": (gemini, ("GEMINI", "GOOGLE"))}


def save(raw: bytes, path: str) -> float:
    if raw[:4] == b"RIFF":
        Path(path).write_bytes(raw)
        with wave.open(path) as w:
            return w.getnframes() / w.getframerate()
    with wave.open(path, "wb") as w:       # raw 16-bit samples at 24 kHz
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(raw)
    return len(raw) / 2 / 24000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor", required=True, choices=sorted(VENDORS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    call, hints = VENDORS[a.vendor]
    key = key_from_env(*hints)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    items = items[:a.limit] if a.limit else items
    Path(a.out).mkdir(parents=True, exist_ok=True)

    def one(it: dict) -> dict:
        path = f"{a.out}/{it['index']:04d}_{it['utt']}.wav"
        err = ""
        for attempt in range(5):
            try:
                t0 = time.perf_counter()
                raw = call(it["text"], a.model, a.voice, key)
                took = time.perf_counter() - t0
                return {"index": it["index"], "sec": round(save(raw, path), 2), "request_sec": round(took, 2)}
            except urllib.error.HTTPError as e:
                err = f"HTTP {e.code}: " + " ".join(e.read()[:900].decode("utf-8", "replace").split())
                if e.code in (400, 401, 403, 404):
                    break
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
            time.sleep(2 * (attempt + 1))
        return {"index": it["index"], "error": err}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(one, items))
    bad = [r for r in rows if "error" in r]
    good = [r for r in rows if "error" not in r]
    for r in bad[:3]:
        print("FAILED", r["index"], r["error"], flush=True)
    summary = {"vendor": a.vendor, "model": a.model, "voice": a.voice, "items": len(items), "failed": len(bad),
               "mean_request_sec": round(sum(r["request_sec"] for r in good) / max(1, len(good)), 2),
               "audio_minutes": round(sum(r["sec"] for r in good) / 60, 1)}
    Path(a.out).parent.joinpath("timing.json").write_text(json.dumps({"summary": summary, "rows": rows}))
    print("VENDOR", json.dumps(summary), flush=True)
    if len(bad) > len(items) // 2:
        sys.exit("more than half of the requests failed")


if __name__ == "__main__":
    main()
