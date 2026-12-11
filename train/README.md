# Training Ullim TTS

Everything runs on [Modal](https://modal.com) GPUs. `ullim_train.py` copies Kyutai's Pocket TTS
code (from `../vendor/pocket-tts`) and `../eval/` into its image and drives Pocket TTS's own
training scripts. Volumes `ullim-data`, `ullim-runs` and `hf-cache` are created on first use.

## 1. Setup

```sh
git clone https://github.com/kyutai-labs/pocket-tts vendor/pocket-tts
git -C vendor/pocket-tts checkout a4a6054        # the commit Ullim was trained with
pip install modal && modal setup
```

Create a Modal secret named `ullim-hf` holding `HF_TOKEN`: a Hugging Face token that can read
`kyutai/pocket-tts` (accept its terms on the model page first).

## 2. Data (open licences only)

```sh
# Korean: 2,277 h of spontaneous speech, 86,224 speakers, aligned and train-ready (about 65 GiB)
modal run --detach train/ullim_data.py::pull --repo seastar105/emilia-yodas-ko-filtered-pocket-tts --dest ko_emilia_yodas
# English: about 1,000 h of HiFiTTS-2 with its published word timings
modal run --detach train/ullim_train.py::prep_en --hours 1000
```

## 3. Check, then prepare once

```sh
modal run train/ullim_train.py::gpu_check
modal run train/ullim_train.py::smoke              # small end-to-end run on 2 archives
modal run --detach train/ullim_train.py::prep      # unpack, joint manifests, shared Korean + English
                                                   # tokenizer (4,000 pieces), latents, bundle
```

## 4. Train

```sh
# Teacher: 336M (316M language model + 20M codec), 24 layers, from Kyutai's English weights, 250,000 steps on one H100
modal run --detach train/ullim_train.py::train_teacher --name t1
# Student: 6 layers, about 100M, guidance distilled into the weights, 200,000 steps on one H100
modal run --detach train/ullim_train.py::train_student --name d1 --teacher t1/checkpoint_00250000.pt
```

Both resume from the newest checkpoint in `/runs/<name>` if a job stops.

Cost of the published model: data preparation and the 336M teacher came to USD 139 of Modal
compute; the student took about 10 more H100-hours. A training hour costs about USD 6 to 7
including CPU and memory.

## 5. Score

```sh
modal run train/ullim_train.py::eval_run --run d1 --tag d1_final --cfg 1.0   # a distilled student
modal run train/ullim_train.py::eval_run --run t1 --tag t1_final --cfg 2.0   # a teacher
modal run train/ullim_train.py::eval_run --run d1 --tag d1_final_fe --cfg 1.0 --frontend
```

Each run builds the CV3-Eval zero-shot sets (`eval/build_cv3.py`), generates every item, and scores
it with `eval/score.py`. Results land in `/runs/eval/<tag>/<set>/scores.json`; the published ones
are in `../eval/results/`. `eval_rival` scores someone else's Pocket TTS checkpoint through exactly
the same path; `eval_vendor` does the same for a commercial speech API (needs a Modal secret named
by `ULLIM_VENDOR_SECRET`, default `ullim-vendor-keys`).

## Optional: the fine-tuned teacher (T2)

`prep_v2` and `train_teacher2` build two-part clips (`eval/build_pairs.py`: the end of one clip, a
short pause, then a whole new sentence in the same voice) and fine-tune the teacher on them. They
read an extra volume, `ullim-extra`, holding Zeroth-Korean (CC BY 4.0) and teacher-made clips of
loanwords and mixed sentences. The published 100M model does not use any of this; it was
distilled from T1.
