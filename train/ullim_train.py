"""Modal app for Ullim: data preparation, latent precompute, tokenizer, training.

The base code (vendor/pocket-tts) is copied into the image at /opt/pocket-tts and run
through its own `uv` environment. Training reads short audio windows even when it trains
from precomputed latents, so every GPU job first unpacks the Korean archives from the
volume onto local disk (`stage`).

    modal run modal/ullim_train.py::gpu_check
    modal run --detach modal/ullim_train.py::prep_en --hours 1000
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "vendor" / "pocket-tts"
REPO = "/opt/pocket-tts"

app = modal.App("ullim-train")
data = modal.Volume.from_name("ullim-data", create_if_missing=True)
runs = modal.Volume.from_name("ullim-runs", create_if_missing=True)
hf = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOL = {"/data": data, "/runs": runs, "/hf": hf}
extra = modal.Volume.from_name("ullim-extra", create_if_missing=True)  # optional: Zeroth-Korean and teacher-made clips, used only by prep_v2 and listen_run (train/README.md)
HF_SECRET = modal.Secret.from_name("ullim-hf")  # HF_TOKEN: a Hugging Face token that can read kyutai/pocket-tts

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install("uv")
    .add_local_dir(str(VENDOR), REPO, copy=True,
                   ignore=[".git", ".venv", "**/__pycache__", "rust", "docs", "tests"])  # .venv: local Mac runs
    .run_commands(f"cd {REPO} && uv sync")
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "UV_NO_SYNC": "1"})
    .run_commands(f"cd {REPO} && uv pip install pyarrow praat-parselmouth")
    .add_local_dir(str(HERE.parent / "eval"), "/opt/ullim_eval", copy=True)
)


def sh(cmd: list[str], **kw) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO, **kw)


def keep_committing(vol: modal.Volume, every: int = 600) -> threading.Event:
    """Commit the volume in the background so a long job's progress survives a restart."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(every):
            try:
                vol.commit()
            except Exception as e:  # a failed background commit must not kill the job
                print("commit failed:", e, flush=True)

    threading.Thread(target=loop, daemon=True).start()
    return stop


@app.function(image=image, volumes=VOL, gpu="T4", timeout=900)
def gpu_check():
    sh(["uv", "run", "python", "-c",
        "import torch,torchaudio,sphn,sentencepiece;"
        "print('torch',torch.__version__,'cuda',torch.cuda.is_available(),"
        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"])


@app.function(image=image, volumes=VOL, timeout=60 * 60 * 20,
              cpu=16, memory=32768, retries=2)
def prep_en(hours: float = 1000):
    """Download the English subset (HiFiTTS-2) and attach the published word timings."""
    stop = keep_committing(data)
    out = f"/data/en_hifitts2/m_{hours:g}h"
    try:
        sh(["uv", "run", "python", "-m", "training.scripts.prepare_data",
            "--hours", str(hours), "--manifests-out", out, "--audio-out", "/data/en_hifitts2",
            "--workers", "16"])
    finally:
        stop.set()
        data.commit()
    for name in ("train_aligned.jsonl", "valid_aligned.jsonl"):
        p = Path(out) / name
        n = sum(1 for _ in p.open()) if p.exists() else -1
        print(name, n, "rows", flush=True)
    return out


# ---------------------------------------------------------------- staging on local disk

LOCAL = "/local"
KO_SRC = "/data/ko_emilia_yodas"
KEEP = ("id", "path", "duration", "transcript", "speaker", "words", "start")


def _extract_one(job: tuple[str, str]) -> tuple[str, int]:
    """Unpack one archive's mp3 files (flat) into its own directory."""
    import tarfile
    tar_path, out_dir = job
    done = Path(out_dir) / ".done"
    if done.exists():
        return tar_path, int(done.read_text())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".mp3"):
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, open(Path(out_dir) / Path(m.name).name, "wb") as f:  # basename only
                while chunk := src.read(1 << 20):
                    f.write(chunk)
            n += 1
    done.write_text(str(n))
    return tar_path, n


def extract_ko(limit: int = 0, workers: int = 16) -> set[str]:
    """Unpack Korean archives to /local/ko/extracted/<archive path>/. Returns the unpacked
    archive keys (e.g. 'data/00/4_000007_000000')."""
    from concurrent.futures import ProcessPoolExecutor
    src = Path(KO_SRC) / "audio_archives"
    tars = sorted(src.rglob("*.tar"))
    if limit:
        tars = tars[:limit]
    jobs = []
    for t in tars:
        key = str(t.relative_to(src).with_suffix(""))
        jobs.append((str(t), f"{LOCAL}/ko/extracted/{key}"))
    t0, total = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (_, n) in enumerate(ex.map(_extract_one, jobs), 1):
            total += n
            if i % 20 == 0 or i == len(jobs):
                print(f"extracted {i}/{len(jobs)} archives, {total} files, {time.time() - t0:.0f} s",
                      flush=True)
    return {str(Path(j[0]).relative_to(src).with_suffix("")) for j in jobs}


def ko_manifest(split: str, out: str, keys: set[str] | None = None, max_rows: int = 0) -> int:
    """Write a plain jsonl manifest with local absolute paths. `keys` limits rows to unpacked
    archives."""
    import gzip
    import json
    n = 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f"{KO_SRC}/manifests/{split}_aligned.jsonl.gz", "rt", encoding="utf-8") as f, \
            open(out, "w", encoding="utf-8") as g:
        for line in f:
            d = json.loads(line)
            rel = d["path"]  # extracted/<key>/<file>.mp3
            if keys is not None and str(Path(rel).parent.relative_to("extracted")) not in keys:
                continue
            row = {k: d[k] for k in KEEP if k in d}
            row["path"] = f"{LOCAL}/ko/{rel}"
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if max_rows and n >= max_rows:
                break
    return n


def write_config(path: str, cfg: dict) -> None:
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=1))  # JSON is valid YAML


KO_SAMPLES = [
    "안녕하세요. 오늘 회의는 오후 세 시에 시작합니다.",
    "아, 진짜요? 저는 그 얘기 처음 들었어요.",
    "이번 분기 매출은 지난해보다 십이 퍼센트 늘었습니다.",
    "The update is ready, 그런데 배포는 내일 하는 게 좋겠어요.",
]


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60 * 2,
              cpu=16, memory=65536)
def smoke(archives: int = 2, steps: int = 150):
    """End-to-end check on a small Korean slice: unpack, manifests, tokenizer, latents,
    a short fine-tune from the English teacher, samples. Proves the pipeline before a real run."""
    import json
    t0 = time.time()
    keys = extract_ko(limit=archives)
    work = f"{LOCAL}/work/smoke"
    n_train = ko_manifest("train", f"{work}/train.jsonl", keys)
    n_valid = ko_manifest("valid", f"{work}/valid.jsonl", keys)
    print(f"rows: train {n_train}, valid {n_valid}; staged in {time.time() - t0:.0f} s", flush=True)
    if n_valid < 64:  # tiny slices may hold few validation rows: borrow the tail of train
        rows = Path(f"{work}/train.jsonl").read_text().splitlines()
        Path(f"{work}/valid.jsonl").write_text("\n".join(rows[-256:]) + "\n")
        Path(f"{work}/train.jsonl").write_text("\n".join(rows[:-256]) + "\n")
    sh(["uv", "run", "python", "-m", "training.scripts.train_tokenizer", f"{work}/tok",
        f"{work}/train.jsonl"])
    run_dir = f"/runs/smoke_{int(t0)}"
    cfg = {
        "model_config": "pocket_tts/config/english_2026-04_24l.yaml",
        "model_overrides": {"flow_lm.lookup_table.tokenizer_path": f"{work}/tok.model",
                            "flow_lm.lookup_table.tokenizer": "sentencepiece"},
        "start_from_pretrained": True, "reset_text_embedding": True,
        "data": {"train_jsonl": f"{work}/train.jsonl", "valid_jsonl": f"{work}/valid.jsonl",
                 "max_duration_sec": 30.0, "max_voice_prompt_sec": 5.0},
        "flow": {"type": "lsd", "kwargs": {}},
        "flow_batch_multiplier": 4, "eos_loss_weight": 0.1, "text_dropout": 0.2,
        "voice_dropout": 0.2,
        "optim": {"lr": 2e-4, "schedule": "constant", "warmup_steps": 50},
        "run_dir": run_dir, "batch_size": 16, "grad_accum_steps": 1, "max_steps": steps,
        "stats_ema_steps": 100, "ema_decay": 0.999, "log_freq": 10, "valid_freq": steps,
        "num_valid_batches": 4, "ckpt_freq": steps, "num_ckpt_keep": 1, "compile": False,
        "sample_sentences": KO_SAMPLES, "sample_freq": steps, "sample_cfg_coef": 2.0,
    }
    write_config(f"{work}/smoke.yaml", cfg)
    t1 = time.time()
    sh(["uv", "run", "python", "-m", "training.train", f"{work}/smoke.yaml"])
    print(f"train wall {time.time() - t1:.0f} s", flush=True)
    files = sorted(str(p.relative_to(run_dir)) for p in Path(run_dir).rglob("*") if p.is_file())
    print("\n".join(files[:40]), flush=True)
    prog = Path(run_dir) / "progress.jsonl"
    if prog.exists():
        print("\n".join(prog.read_text().splitlines()[-6:]), flush=True)
    lat = list(Path(work).glob("latents/*"))
    print("latents dirs", [str(x) for x in lat], "meta", list(Path(work).glob("*_latents.meta.json")))
    runs.commit()
    return {"run_dir": run_dir, "train_rows": n_train, "valid_rows": n_valid,
            "total_s": round(time.time() - t0)}


# ---------------------------------------------------------------- full preparation and training

PREP = "/data/prep/v1"          # persisted: manifests, tokenizer, latents bundle
WORK = f"{LOCAL}/work/v1"       # per-job local copy; manifests are written with these paths
EN_MAN = "/data/en_hifitts2/m_1000h"


def _concat(out: str, parts: list[str]) -> int:
    n = 0
    with open(out, "w", encoding="utf-8") as g:
        for p in parts:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        g.write(line if line.endswith("\n") else line + "\n")
                        n += 1
    return n


def base_config(run_dir: str, tok: str, **over) -> dict:
    """Teacher fine-tune from the English 24-layer model (finetune_language.yaml values)."""
    cfg = {
        "model_config": "pocket_tts/config/english_2026-04_24l.yaml",
        "model_overrides": {"flow_lm.lookup_table.tokenizer_path": tok,
                            "flow_lm.lookup_table.tokenizer": "sentencepiece"},
        "start_from_pretrained": True, "reset_text_embedding": True,
        "data": {"train_jsonl": f"{WORK}/train.jsonl", "valid_jsonl": f"{WORK}/valid.jsonl",
                 "max_duration_sec": 30.0, "max_voice_prompt_sec": 5.0, "loader_procs": 6},
        "flow": {"type": "lsd", "kwargs": {}},
        "flow_batch_multiplier": 4, "eos_loss_weight": 0.1, "text_dropout": 0.2,
        "voice_dropout": 0.2,
        "optim": {"lr": 2e-4, "schedule": "constant", "warmup_steps": 1000},
        "run_dir": run_dir, "batch_size": 64, "grad_accum_steps": 1, "max_steps": 250000,
        "stats_ema_steps": 1000, "ema_decay": 0.999, "log_freq": 100, "valid_freq": 5000,
        "ckpt_freq": 5000, "num_ckpt_keep": 3,
        "sample_sentences": KO_SAMPLES + ["Hello, this is a quick check of the English voice."],
        "sample_freq": 10000, "sample_cfg_coef": 2.0,
    }
    cfg.update(over)
    return cfg


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60 * 10,
              cpu=32, memory=131072)
def prep():
    """One-time: unpack Korean audio, build the Korean + English manifests, train the shared
    tokenizer, encode every training row to latents, and store all of it on the volume."""
    import shutil
    t0 = time.time()
    extract_ko(workers=28)
    Path(WORK).mkdir(parents=True, exist_ok=True)
    n_ko = ko_manifest("train", f"{WORK}/ko_train.jsonl")
    n_kov = ko_manifest("valid", f"{WORK}/ko_valid.jsonl", max_rows=2000)
    n_tr = _concat(f"{WORK}/train.jsonl", [f"{WORK}/ko_train.jsonl", f"{EN_MAN}/train_aligned.jsonl"])
    n_va = _concat(f"{WORK}/valid.jsonl", [f"{WORK}/ko_valid.jsonl", f"{EN_MAN}/valid_aligned.jsonl"])
    print(f"rows: ko train {n_ko}, ko valid {n_kov}, train total {n_tr}, valid total {n_va}; "
          f"{time.time() - t0:.0f} s", flush=True)
    sh(["uv", "run", "python", "-m", "training.scripts.train_tokenizer", f"{WORK}/tok_koen_4000",
        f"{WORK}/train.jsonl"])
    write_config(f"{WORK}/prep.yaml", base_config("/runs/_prep", f"{WORK}/tok_koen_4000.model"))
    t1 = time.time()
    sh(["uv", "run", "python", "-m", "training.scripts.precompute_latents", f"{WORK}/prep.yaml",
        "--batch-size", "32", "--decode-workers", "28"])
    print(f"latents encoded in {time.time() - t1:.0f} s", flush=True)
    Path(PREP).mkdir(parents=True, exist_ok=True)
    t2 = time.time()
    sh(["tar", "-cf", f"{PREP}/latents.tar", "-C", WORK, "latents"])
    for name in ("train.jsonl", "valid.jsonl", "train_latents.jsonl", "train_latents.meta.json",
                 "tok_koen_4000.model", "tok_koen_4000.vocab"):
        shutil.copy(f"{WORK}/{name}", f"{PREP}/{name}")
    data.commit()
    size = os.path.getsize(f"{PREP}/latents.tar") / 2**30
    msg = (f"prep done: train rows {n_tr}, valid rows {n_va}, latents bundle {size:.1f} GiB "
           f"(packed in {time.time() - t2:.0f} s), total {time.time() - t0:.0f} s")
    print(msg, flush=True)
    return msg


def drop_unaligned(path: str) -> tuple[int, int]:
    """Remove rows that have no word timings: the loader stops the whole run on one of them
    (it cannot cut a voice prompt without a word boundary). Rewrites the file in place;
    a latents manifest keeps each row's own `latents_file`, so removing rows is safe."""
    import json
    kept = dropped = 0
    tmp = path + ".tmp"
    with open(path, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            words = json.loads(line).get("words")
            usable = bool(words) and sum(
                1 for i in range(1, len(words))
                if words[i - 1].get("end") is not None and words[i].get("start") is not None) > 0
            if usable:
                g.write(line if line.endswith("\n") else line + "\n")
                kept += 1
            else:
                dropped += 1
    os.replace(tmp, path)
    return kept, dropped


def stage_for_training() -> None:
    """Bring a fresh container to the state `prep` left: Korean audio unpacked, manifests,
    tokenizer and latents at the same local paths."""
    import shutil
    t0 = time.time()
    extract_ko(workers=28)
    Path(WORK).mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "valid.jsonl", "train_latents.jsonl", "train_latents.meta.json",
                 "tok_koen_4000.model", "tok_koen_4000.vocab"):
        shutil.copy(f"{PREP}/{name}", f"{WORK}/{name}")
    sh(["tar", "-xf", f"{PREP}/latents.tar", "-C", WORK])
    for name in ("train_latents.jsonl", "valid.jsonl"):
        kept, dropped = drop_unaligned(f"{WORK}/{name}")
        print(f"{name}: kept {kept}, dropped {dropped} rows without word timings", flush=True)
    print(f"staged for training in {time.time() - t0:.0f} s", flush=True)


PREP2 = "/data/prep/v2"         # two-part clips (eval/build_pairs.py): audio, latents, manifests
PAIRS = f"{LOCAL}/pairs"


@app.function(image=image, volumes={**VOL, "/extra": extra}, secrets=[HF_SECRET], gpu="L40S",
              timeout=60 * 60 * 6, cpu=32, memory=131072)
def prep_v2(emilia: int = 40000, limit_archives: int = 0):
    """Build the two-part clips, encode them to latents, and store audio, latents and manifests
    in /data/prep/v2. The first training set (v1) is not touched."""
    import json
    import shutil
    t0 = time.time()
    keys = extract_ko(limit=limit_archives, workers=28)
    Path(WORK).mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "valid.jsonl", "tok_koen_4000.model", "tok_koen_4000.vocab"):
        shutil.copy(f"{PREP}/{name}", f"{WORK}/{name}")
    if limit_archives:   # test run on a slice: keep only rows whose audio is unpacked
        rows = [l for l in open(f"{WORK}/train.jsonl", encoding="utf-8")
                if not json.loads(l)["path"].startswith(f"{LOCAL}/ko/")
                or str(Path(json.loads(l)["path"]).parent.relative_to(f"{LOCAL}/ko/extracted")) in keys]
        Path(f"{WORK}/train.jsonl").write_text("".join(rows), encoding="utf-8")
    # The earlier clips sit on a network volume where one file open costs about 0.1 s; 34,000
    # sequential opens took over 25 minutes. Copy them to local disk with many threads first.
    from concurrent.futures import ThreadPoolExecutor
    t_copy = time.time()
    jobs = []
    for sub in ("zeroth_train", "synth_mono_v1", "synth_cs_v1"):
        Path(f"{LOCAL}/extra/{sub}/wav").mkdir(parents=True, exist_ok=True)
        for name in ("manifest.full.jsonl", "manifest.kept.jsonl"):
            if os.path.exists(f"/extra/{sub}/{name}"):
                shutil.copy(f"/extra/{sub}/{name}", f"{LOCAL}/extra/{sub}/{name}")
        jobs += [(e.path, f"{LOCAL}/extra/{sub}/wav/{e.name}") for e in os.scandir(f"/extra/{sub}/wav")]
    with ThreadPoolExecutor(max_workers=96) as ex:
        list(ex.map(lambda j: shutil.copyfile(*j), jobs))
    print(f"copied {len(jobs)} earlier clips to local disk in {time.time() - t_copy:.0f} s", flush=True)
    sh(["uv", "run", "python", "/opt/ullim_eval/build_pairs.py", "--work", WORK, "--extra", f"{LOCAL}/extra",
        "--out", PAIRS, "--emilia", str(emilia), "--workers", "28"])
    cfg = base_config("/runs/_prep2", f"{WORK}/tok_koen_4000.model")
    cfg["data"]["train_jsonl"] = f"{WORK}/pairs.jsonl"
    write_config(f"{WORK}/prep2.yaml", cfg)
    t1 = time.time()
    sh(["uv", "run", "python", "-m", "training.scripts.precompute_latents", f"{WORK}/prep2.yaml",
        "--batch-size", "32", "--decode-workers", "28"])
    print(f"latents encoded in {time.time() - t1:.0f} s", flush=True)
    Path(PREP2).mkdir(parents=True, exist_ok=True)
    tag = next(p.name for p in Path(f"{WORK}/latents").iterdir() if any(p.glob("pairs_*")))
    sh(["bash", "-c", f"cd {WORK} && find latents/{tag} -name 'pairs_*' > pairs_latents.list && "
                      f"tar -cf {PREP2}/pairs_latents.tar -T pairs_latents.list"])
    sh(["tar", "-cf", f"{PREP2}/pairs_audio.tar", "-C", LOCAL, "pairs"])
    for name in ("pairs.jsonl", "pairs_latents.jsonl", "pairs_latents.meta.json", "pairs.summary.json"):
        shutil.copy(f"{WORK}/{name}", f"{PREP2}/{name}")
    data.commit()
    summary = json.loads(Path(f"{WORK}/pairs.summary.json").read_text())
    v1_meta = json.loads(Path(f"{PREP}/train_latents.meta.json").read_text())
    v2_meta = json.loads(Path(f"{WORK}/pairs_latents.meta.json").read_text())
    msg = {"pairs": summary, "audio_gib": round(os.path.getsize(f"{PREP2}/pairs_audio.tar") / 2**30, 1),
           "same_mimi": v1_meta.get("mimi_hash") == v2_meta.get("mimi_hash"),
           "stitch_frames": [v1_meta.get("stitch_frames"), v2_meta.get("stitch_frames")],
           "total_s": round(time.time() - t0)}
    print("PREP2", json.dumps(msg), flush=True)
    return msg


def stage_pairs(weight: int = 2) -> None:
    """After stage_for_training: add the two-part clips to the staged training set, each row
    `weight` times. Latents files and audio keep the paths they had in prep_v2."""
    t0 = time.time()
    sh(["tar", "-xf", f"{PREP2}/pairs_audio.tar", "-C", LOCAL])
    sh(["tar", "-xf", f"{PREP2}/pairs_latents.tar", "-C", WORK])
    for src, dst in (("pairs.jsonl", "train.jsonl"), ("pairs_latents.jsonl", "train_latents.jsonl")):
        rows = Path(f"{PREP2}/{src}").read_text(encoding="utf-8")
        with open(f"{WORK}/{dst}", "a", encoding="utf-8") as f:
            for _ in range(weight):
                f.write(rows if rows.endswith("\n") else rows + "\n")
    n = sum(1 for _ in open(f"{PREP2}/pairs.jsonl", encoding="utf-8"))
    print(f"two-part clips staged: {n} rows x {weight} in {time.time() - t0:.0f} s", flush=True)


def student_config(run_dir: str, tok: str, teacher_ckpt: str, layers: int = 6) -> dict:
    """Depth distillation with guidance 2.0 baked in (depth_distill.yaml values). Student and
    teacher are built from the same base config, so both use the Mimi the latents were made with."""
    tok_over = {"flow_lm.lookup_table.tokenizer_path": tok,
                "flow_lm.lookup_table.tokenizer": "sentencepiece"}
    base = "pocket_tts/config/english_2026-04_24l.yaml"
    return {
        "model_config": base,
        "model_overrides": {**tok_over, "flow_lm.transformer.num_layers": layers},
        "start_from_pretrained": False,
        "distill_cfg_coef": 2.0,
        "distill_teacher_config": base,
        "distill_teacher_overrides": {**tok_over, "flow_lm.transformer.num_layers": 24},
        "distill_teacher_weights": teacher_ckpt,
        "data": {"train_jsonl": f"{WORK}/train.jsonl", "valid_jsonl": f"{WORK}/valid.jsonl",
                 "loader_procs": 6},
        "flow": {"type": "lsd", "kwargs": {}},
        "text_dropout": 0.0, "voice_dropout": 0.0,
        "optim": {"lr": 4e-4, "schedule": "cosine", "warmup_steps": 1000},
        "run_dir": run_dir, "batch_size": 64, "grad_accum_steps": 1, "max_steps": 200000,
        "ema_decay": 0.9999, "log_freq": 100, "valid_freq": 5000, "ckpt_freq": 5000,
        "num_ckpt_keep": 4,
        "sample_sentences": KO_SAMPLES + ["Hello, this is a quick check of the English voice."],
        "sample_freq": 10000,
    }


def _train(name: str, gpus: int, over: dict, cfg: dict | None = None, pairs: int = 0) -> str:
    stage_for_training()
    if pairs:
        stage_pairs(pairs)
    run_dir = f"/runs/{name}"
    cfg = cfg or base_config(run_dir, f"{WORK}/tok_koen_4000.model")
    if gpus > 1:
        cfg["batch_size"] = max(1, 64 // gpus)
    for k, v in over.items():  # dotted keys reach into nested sections, e.g. "optim.lr"
        d = cfg
        *head, last = k.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = v
    write_config(f"{WORK}/{name}.yaml", cfg)
    stop = keep_committing(runs)
    try:
        if gpus > 1:
            sh(["uv", "run", "torchrun", "--nproc-per-node", str(gpus), "-m", "training.train",
                f"{WORK}/{name}.yaml"])
        else:
            sh(["uv", "run", "python", "-m", "training.train", f"{WORK}/{name}.yaml"])
    finally:
        stop.set()
        runs.commit()
    return run_dir


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="H100", timeout=60 * 60 * 24,
              cpu=32, memory=131072)
def train_teacher(name: str = "t1", max_steps: int = 250000, overrides: str = ""):
    """Teacher run on one H100. Resumes from the newest checkpoint in /runs/<name>.
    `overrides` is JSON, e.g. '{"optim.lr": 1e-4}'."""
    import json
    over = {"max_steps": max_steps, **(json.loads(overrides) if overrides else {})}
    return _train(name, 1, over)


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="H100", timeout=60 * 60 * 24,
              cpu=32, memory=131072)
def train_teacher2(name: str = "t2", start: str = "t1", max_steps: int = 40000, lr: float = 1e-4,
                   pairs: int = 2, overrides: str = ""):
    """Fine-tune a finished teacher on the first training set plus the two-part clips.
    Starts from /runs/<start>/model.safetensors (its averaged weights), same tokenizer, so the
    text embedding is kept. Resumes from the newest checkpoint in /runs/<name> if there is one."""
    import json
    run_dir = f"/runs/{name}"
    cfg = base_config(run_dir, f"{WORK}/tok_koen_4000.model")
    cfg["model_overrides"]["weights_path"] = f"/runs/{start}/model.safetensors"
    cfg["reset_text_embedding"] = False
    cfg["optim"] = {"lr": lr, "schedule": "cosine", "warmup_steps": 500}
    cfg.update({"max_steps": max_steps, "valid_freq": 5000, "ckpt_freq": 5000, "sample_freq": 10000})
    over = json.loads(overrides) if overrides else {}
    return _train(name, 1, over, cfg=cfg, pairs=pairs)


# ---------------------------------------------------------------- evaluation

EVAL_SETS = {"cv3ko": ("zero_shot_ko", "ko"), "cv3en": ("zero_shot_en", "en")}


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60 * 3,
              cpu=8, memory=32768)
def eval_run(run: str = "t1", checkpoint: str = "", sets: str = "cv3ko,cv3en", tag: str = "",
             cfg: float = 2.0, temp: float = 0.3, limit: int = 0, use_ema: bool = True,
             batch: int = 12, frontend: bool = False, max_sec: float = 30.0):
    """Generate the test sets with a trained run and score them with the shared scorer.
    frontend=True sends the target text through eval/frontend.py before the model speaks it.
    Results: /runs/eval/<tag>/<set>/{wav/, scores.json}."""
    import json
    import shutil
    Path(WORK).mkdir(parents=True, exist_ok=True)
    for name in ("tok_koen_4000.model", "tok_koen_4000.vocab"):  # args.yaml points here
        shutil.copy(f"{PREP}/{name}", f"{WORK}/{name}")
    root = f"{LOCAL}/eval"
    tag = tag or (run + ("_" + Path(checkpoint).stem if checkpoint else "_final"))
    out = {}
    for name in [x for x in sets.split(",") if x]:
        split, lang = EVAL_SETS[name]
        sh(["uv", "run", "python", "/opt/ullim_eval/build_cv3.py", split, name, root, str(limit)]
           + (["fe"] if frontend else []))
        dst = f"/runs/eval/{tag}/{name}"
        shutil.rmtree(dst, ignore_errors=True)
        cmd = ["uv", "run", "python", "-m", "training.eval.librispeech", f"/runs/{run}",
               "--librispeech-root", root, "--prompt-root", root, "--list", f"{root}/{name}.lst",
               "--asr", "openai/whisper-large-v3", "--temp", str(temp), "--cfg", str(cfg),
               "--n-steps", "1", "--eos-threshold", "-1", "--max-sec", str(max_sec),
               "--save-audio", f"{dst}/wav",
               "--batch-size", str(batch)]  # the script's default 48 needs an 80 GB card
        if use_ema:
            cmd.append("--use-ema")
        if checkpoint:
            cmd += ["--checkpoint", f"/runs/{run}/{checkpoint}"]
        sh(cmd)
        sh(["uv", "run", "python", "/opt/ullim_eval/score.py", "--items", f"{root}/{name}.items.jsonl",
            "--wav-dir", f"{dst}/wav", "--lang", lang, "--out", f"{dst}/scores.json",
            "--system", tag])
        shutil.copy(f"{root}/{name}.items.jsonl", f"{dst}/items.jsonl")
        out[name] = json.load(open(f"{dst}/scores.json"))["summary"]
        runs.commit()
    print("EVAL", json.dumps(out, ensure_ascii=False), flush=True)
    return out


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60, cpu=4, memory=16384)
def eval_floor(sets: str = "cv3ko", limit: int = 0):
    """Score the real voice-prompt recordings of a test set against their own transcripts, with
    the shared scorer. This is the error the scorer reports on real human speech: the floor
    below which a lower model score means nothing. Results: /runs/eval/floor_real/<set>/scores.json."""
    import json
    import shutil
    root = f"{LOCAL}/eval"
    out = {}
    for name in [x for x in sets.split(",") if x]:
        split, lang = EVAL_SETS[name]
        sh(["uv", "run", "python", "/opt/ullim_eval/build_cv3.py", split, name, root, str(limit)])
        rows = [json.loads(x) for x in open(f"{root}/{name}.items.jsonl", encoding="utf-8")]
        wav_dir = f"{root}/{name}_floor_wav"
        Path(wav_dir).mkdir(parents=True, exist_ok=True)
        for r in rows:  # the scorer finds a clip by "<index>_<utt>.wav"; it reads flac content too
            shutil.copy(r["prompt"], f"{wav_dir}/{r['index']:04d}_{r['utt']}.wav")
            r["text"] = r["prompt_text"]
        items = f"{root}/{name}.floor.items.jsonl"
        with open(items, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dst = f"/runs/eval/floor_real/{name}"
        Path(dst).mkdir(parents=True, exist_ok=True)
        sh(["uv", "run", "python", "/opt/ullim_eval/score.py", "--items", items, "--wav-dir", wav_dir,
            "--lang", lang, "--out", f"{dst}/scores.json", "--system", "real_speech"])
        out[name] = json.load(open(f"{dst}/scores.json"))["summary"]
        runs.commit()
    print("FLOOR", json.dumps(out, ensure_ascii=False), flush=True)
    return out


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60, cpu=4, memory=16384)
def rescore(tag: str = "d1_final", sets: str = "cv3ko", pad_ms: int = 0, out_tag: str = ""):
    """Score clips that are already on the volume again, without generating them: for a scorer
    change or the --pad-ms test. Results: /runs/eval/<out_tag>/<set>/scores.json."""
    import json
    root = f"{LOCAL}/eval"
    out_tag = out_tag or f"{tag}_pad{pad_ms}"
    out = {}
    for name in [x for x in sets.split(",") if x]:
        split, lang = EVAL_SETS[name]
        sh(["uv", "run", "python", "/opt/ullim_eval/build_cv3.py", split, name, root, "0"])
        dst = f"/runs/eval/{out_tag}/{name}"
        Path(dst).mkdir(parents=True, exist_ok=True)
        sh(["uv", "run", "python", "/opt/ullim_eval/score.py", "--items", f"{root}/{name}.items.jsonl",
            "--wav-dir", f"/runs/eval/{tag}/{name}/wav", "--lang", lang, "--out", f"{dst}/scores.json",
            "--system", out_tag, "--pad-ms", str(pad_ms)])
        out[name] = json.load(open(f"{dst}/scores.json"))["summary"]
        runs.commit()
    print("RESCORE", json.dumps(out, ensure_ascii=False), flush=True)
    return out


LISTEN_VOICES = ["04867", "09669", "10455", "14093", "15875", "19235", "21148"]   # clean Zeroth-Korean voices chosen by ear for listening pages (not shipped as preset voices)
LISTEN_TEXTS = [
    "안녕하세요. 오늘 회의는 오후 세 시에 시작합니다.",
    "아, 진짜요? 저는 그 얘기 처음 들었어요.",
    "이번 분기 매출은 지난해보다 십이 퍼센트 늘었습니다.",
    "The update is ready, 그런데 배포는 내일 하는 게 좋겠어요.",
    "음, 글쎄요. 주말에는 그냥 집에서 쉬고 싶어요. 요즘 너무 바빴거든요.",
    "죄송하지만, 다시 한 번 천천히 말씀해 주시겠어요?",
]


@app.function(image=image, volumes={**VOL, "/extra": extra}, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60,
              cpu=8, memory=32768)
def listen_run(run: str = "t2", checkpoint: str = "", tag: str = "", cfg: float = 2.0, temp: float = 0.3):
    """Speak the six listening sentences in the seven accepted clean voices with a trained run, through
    the same generation path as the scored runs. For a side-by-side page, not for scores.
    Clips: /runs/eval/<tag>/listen/wav/<row as 4 digits>_listen-<row>.wav, row = voice * 6 + sentence."""
    import json
    import shutil
    Path(WORK).mkdir(parents=True, exist_ok=True)
    for name in ("tok_koen_4000.model", "tok_koen_4000.vocab"):
        shutil.copy(f"{PREP}/{name}", f"{WORK}/{name}")
    root = f"{LOCAL}/eval"
    tag = tag or f"{run}_listen"
    prep = (
        "import json, sys, soundfile as sf\n"
        "from pathlib import Path\n"
        "root, voices, texts = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])\n"
        "said = {json.loads(l)['id']: json.loads(l)['text'] for l in open('/extra/zeroth_train/manifest.full.jsonl', encoding='utf-8')}\n"
        "Path(root, 'listen').mkdir(parents=True, exist_ok=True)\n"
        "with open(Path(root, 'listen.lst'), 'w', encoding='utf-8') as lst:\n"
        "    for v, voice in enumerate(voices):\n"
        "        wav, sr = sf.read(f'/extra/zeroth_train/wav/zeroth_tr_{voice}.wav', dtype='float32', always_2d=True)\n"
        "        for t, text in enumerate(texts):\n"
        "            utt = f'listen-{v * len(texts) + t:06d}'\n"
        "            sf.write(str(Path(root, 'listen', utt + '.flac')), wav.mean(axis=1), sr)\n"
        "            dur = len(wav) / sr\n"
        "            ptext = said['zeroth_tr_' + voice]\n"
        "            lst.write(f'{utt}\\t{dur:.2f}\\t{ptext}\\t{utt}\\t{dur:.2f}\\t{text}\\n')\n"
    )
    sh(["uv", "run", "python", "-c", prep, root, json.dumps(LISTEN_VOICES), json.dumps(LISTEN_TEXTS, ensure_ascii=False)])
    dst = f"/runs/eval/{tag}/listen"
    shutil.rmtree(dst, ignore_errors=True)
    cmd = ["uv", "run", "python", "-m", "training.eval.librispeech", f"/runs/{run}",
           "--librispeech-root", root, "--prompt-root", root, "--list", f"{root}/listen.lst",
           "--asr", "openai/whisper-large-v3", "--temp", str(temp), "--cfg", str(cfg),
           "--n-steps", "1", "--eos-threshold", "-1", "--max-sec", "29.5",
           "--save-audio", f"{dst}/wav", "--batch-size", "12", "--use-ema"]
    if checkpoint:
        cmd += ["--checkpoint", f"/runs/{run}/{checkpoint}"]
    sh(cmd)
    n = len(list(Path(f"{dst}/wav").glob("*.wav")))
    runs.commit()
    print("LISTEN", json.dumps({"tag": tag, "clips": n}), flush=True)
    return n


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET, modal.Secret.from_name(os.environ.get("ULLIM_VENDOR_SECRET", "ullim-vendor-keys"))],
              gpu="L40S", timeout=60 * 60 * 2, cpu=4, memory=16384)
def eval_vendor(vendor: str = "gemini", model: str = "gemini-3.8-flash-tts", voice: str = "Kore",
                sets: str = "cv3ko", limit: int = 0, tag: str = ""):
    """Speak a test set with a commercial API (preset voice, eval/gen_vendor.py) and score it with
    the shared scorer. Measurement only: these clips are never training data.
    Results: /runs/eval/<tag>/<set>/{wav/, scores.json, timing.json}."""
    import json
    import shutil
    root = f"{LOCAL}/eval"
    tag = tag or f"vendor_{vendor}_{model.replace('.', '').replace('-', '_')}"
    out = {}
    for name in [x for x in sets.split(",") if x]:
        split, lang = EVAL_SETS[name]
        sh(["uv", "run", "python", "/opt/ullim_eval/build_cv3.py", split, name, root, str(limit)])
        dst = f"/runs/eval/{tag}/{name}"
        shutil.rmtree(dst, ignore_errors=True)
        sh(["uv", "run", "python", "/opt/ullim_eval/gen_vendor.py", "--vendor", vendor, "--model", model,
            "--voice", voice, "--items", f"{root}/{name}.items.jsonl", "--out", f"{dst}/wav"])
        sh(["uv", "run", "python", "/opt/ullim_eval/score.py", "--items", f"{root}/{name}.items.jsonl",
            "--wav-dir", f"{dst}/wav", "--lang", lang, "--out", f"{dst}/scores.json", "--system", tag])
        out[name] = {**json.load(open(f"{dst}/scores.json"))["summary"],
                     "timing": json.load(open(f"{dst}/timing.json"))["summary"]}
        runs.commit()
    print("VENDOR_EVAL", json.dumps(out, ensure_ascii=False), flush=True)
    return out


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="L40S", timeout=60 * 60 * 3,
              cpu=8, memory=32768)
def eval_rival(name: str, repo: str, subdir: str, step: int, tok_repo: str,
               tok_file: str = "tokenizer.model", sets: str = "cv3ko", cfg: float = 2.0,
               frontend: bool = False, max_sec: float = 29.5):
    """Score someone else's Pocket TTS training checkpoint with exactly our evaluation path.

    `repo/subdir` must hold args.yaml and checkpoint_<step>.pt, as a Pocket TTS run dir does.
    The run dir is rebuilt under /runs/rivals/<name>; only the tokenizer path is changed.
    Use cfg 2.0 for a teacher and 1.0 for a distilled student, as for our own runs.
    max_sec 29.5: a clip that never stops is cut there. At exactly 30.0 s Whisper's input is one
    frame too long and the base script crashes; the cut clip is still scored, as an error."""
    dst = Path(f"/runs/rivals/{name}")
    dst.mkdir(parents=True, exist_ok=True)
    # yaml and huggingface_hub live in the repo's environment, not in this function's Python.
    prep = (
        "import dataclasses, shutil, sys, typing, yaml\n"
        "from pathlib import Path\n"
        "from huggingface_hub import hf_hub_download\n"
        "from training.args import TrainArgs\n"
        "def prune(cls, d, where=''):\n"
        "    hints, out = typing.get_type_hints(cls), {}\n"
        "    for k, v in d.items():\n"
        "        if k not in hints:\n"
        "            print('DROPPED_KEY', where + k, '=', v); continue\n"
        "        nested = dataclasses.is_dataclass(hints[k]) and isinstance(v, dict)\n"
        "        out[k] = prune(hints[k], v, where + k + '.') if nested else v\n"
        "    return out\n"
        "repo, subdir, step, tok_repo, tok_file, dst = sys.argv[1:7]\n"
        "dst = Path(dst); ckpt = 'checkpoint_%08d.pt' % int(step)\n"
        "if not (dst / ckpt).exists():\n"
        "    shutil.copy(hf_hub_download(repo, subdir + '/' + ckpt), dst / ckpt)\n"
        "shutil.copy(hf_hub_download(tok_repo, tok_file), dst / 'tokenizer.model')\n"
        "args = prune(TrainArgs, yaml.safe_load(open(hf_hub_download(repo, subdir + '/args.yaml'))))\n"
        "tok = str(dst / 'tokenizer.model')\n"
        "args['run_dir'] = str(dst)\n"
        "over = {'flow_lm.lookup_table.tokenizer_path': tok, 'flow_lm.lookup_table.tokenizer': 'sentencepiece'}\n"
        "args.setdefault('model_overrides', {}).update(over)\n"
        "if args.get('distill_teacher_overrides'):\n"
        "    args['distill_teacher_overrides'].update(over)\n"
        "yaml.safe_dump(args, open(dst / 'args.yaml', 'w'), allow_unicode=True)\n"
        "print('rival run dir ready', sorted(p.name for p in dst.iterdir()))\n"
    )
    sh(["uv", "run", "python", "-c", prep, repo, subdir, str(step), tok_repo, tok_file, str(dst)])
    runs.commit()
    return eval_run.local(run=f"rivals/{name}", sets=sets, tag=f"rival_{name}" + ("_fe" if frontend else ""),
                          cfg=cfg, frontend=frontend, max_sec=max_sec)


@app.function(image=image, volumes=VOL, secrets=[HF_SECRET], gpu="H100", timeout=60 * 60 * 24,
              cpu=24, memory=98304)
def train_student(name: str = "d1", teacher: str = "t1/checkpoint_00250000.pt", layers: int = 6,
                  max_steps: int = 200000, overrides: str = ""):
    """Distil a trained teacher into a shallower student (same width). Resumes from /runs/<name>."""
    import json
    cfg = student_config(f"/runs/{name}", f"{WORK}/tok_koen_4000.model", f"/runs/{teacher}", layers)
    over = {"max_steps": max_steps, **(json.loads(overrides) if overrides else {})}
    return _train(name, 1, over, cfg)
