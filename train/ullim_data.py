"""Modal app: copy open datasets from Hugging Face onto the project volume.

Archives are stored as they are (no extraction on the volume); training jobs unpack
them onto local disk at start. CPU only.

    modal run --detach modal/ullim_data.py::pull --repo seastar105/emilia-yodas-ko-filtered-pocket-tts --dest ko_emilia_yodas
    modal run modal/ullim_data.py::ls --path /data
"""
from __future__ import annotations

import modal

app = modal.App("ullim-data")
data = modal.Volume.from_name("ullim-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("huggingface_hub>=0.34", "hf_transfer")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}))


@app.function(image=image, volumes={"/data": data}, timeout=60 * 60 * 8, cpu=4, memory=8192)
def pull(repo: str, dest: str, repo_type: str = "dataset", allow: str = ""):
    """Download one repo snapshot to /data/<dest>. Resumable: finished files are skipped."""
    import os
    import time
    from huggingface_hub import snapshot_download

    out = f"/data/{dest}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    patterns = [p for p in allow.split(",") if p] or None
    for attempt in range(1, 6):
        try:
            snapshot_download(repo, repo_type=repo_type, local_dir=out, allow_patterns=patterns,
                              max_workers=8)
            break
        except Exception as e:  # network stalls: commit what we have and retry
            print(f"attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
            data.commit()
            time.sleep(20)
    else:
        raise RuntimeError("download failed after 5 attempts")
    n, size = 0, 0
    for root, _, files in os.walk(out):
        if "/.cache" in root:
            continue
        for f in files:
            n += 1
            size += os.path.getsize(os.path.join(root, f))
    data.commit()
    msg = f"{repo} -> {out}: {n} files, {size / 2**30:.1f} GiB, {time.time() - t0:.0f} s"
    print(msg, flush=True)
    return msg


@app.function(image=image, volumes={"/data": data}, timeout=600)
def ls(path: str = "/data"):
    import os
    rows = []
    for name in sorted(os.listdir(path)):
        p = os.path.join(path, name)
        if os.path.isdir(p):
            n = sum(len(f) for _, _, f in os.walk(p))
            rows.append(f"{name}/  {n} files")
        else:
            rows.append(f"{name}  {os.path.getsize(p)} bytes")
    print("\n".join(rows))
    return rows
