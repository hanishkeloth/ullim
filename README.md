# Ullim TTS (울림): small Korean and English text-to-speech with voice cloning

**Ullim TTS** is an open text-to-speech model for **Korean and English** with **zero-shot voice
cloning**. It has 109.5 million parameters, speaks in a voice copied from a 5 to 30 second
recording, and runs in real time on a laptop CPU: first audio in 33 to 74 ms and 4 to 11 times
faster than real time on an Apple M5 Max, with no GPU. On the CV3-Eval Korean zero-shot test it
reaches a **4.91% character error rate**, against 5.73% for the published community Korean
Pocket TTS teacher, measured with the same scorer.

- **Model weights:** [huggingface.co/Hanish/ullim](https://huggingface.co/Hanish/ullim) (CC BY 4.0, access terms for voice cloning)
- **Smaller sizes:** [Ullim TTS 50M](https://huggingface.co/Hanish/ullim-50m) (49.4M, as accurate in Korean as the 100M) and [Ullim TTS 23M](https://huggingface.co/Hanish/ullim-23m) (23.0M), same licence and access terms
- **Try it in the browser:** [Ullim TTS demo](https://huggingface.co/spaces/Hanish/ullim-demo) (your own voice, free CPU)
- **Code in this repository:** MIT
- **Built on:** [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
- **Author:** Hanish Keloth

Ullim (울림) means "resonance" in Korean.

## Quick start

The model has access terms because it can copy voices. Accept them once on the
[model page](https://huggingface.co/Hanish/ullim), then sign in with `hf auth login`.

```sh
pip install pocket-tts scipy
python example.py --voice my_voice.wav --text "안녕하세요. 저는 울림입니다." --out hello.wav
```

```python
import scipy.io.wavfile
from pocket_tts import TTSModel
from ullim_frontend import normalise

model = TTSModel.load_model(config="hf://Hanish/ullim/ullim.yaml")
voice = model.get_state_for_audio_prompt("my_voice.wav")   # 5 to 30 s, one speaker, clean
audio = model.generate_audio(voice, normalise("안녕하세요. 저는 울림입니다."))
scipy.io.wavfile.write("out.wav", model.sample_rate, audio.numpy())
```

`ullim_frontend.py` turns written text into the words to speak (English numbers, units and
currency; bracketed Latin glosses after Korean words). Run every text through it.

The model copies the recording it is given, including noise, room and pace. A clean, close
recording gives clean speech.

## Results

Measured by us with one scorer on the CV3-Eval zero-shot sets (500 Korean and 500 English items):
Whisper large-v3 with the language fixed for the words, WavLM speaker similarity to the voice
sample, UTMOS for quality. Temperature 0.3, one run each. Two runs of the same model differ by
about 0.1 point in Korean and 0.2 to 0.35 point in English.

| | Korean | English |
|---|---|---|
| Error rate | CER 4.91% | WER 5.46%; 3.83% with the text front end |
| Voice similarity | 0.929 | 0.824 |
| UTMOS | 2.93 | 3.78 |

Same scorer, same Korean items:

| System | Size | Korean CER |
|---|---|---|
| Real recordings (the scorer's own floor) | | 0.79% |
| **Ullim TTS 100M (this model)** | 109.5M | **4.91%** |
| Ullim teacher (not released) | 336.1M | 4.88% |
| `seastar105/pocket-tts-korean-300m`, published weights | 336.1M | 5.73% |

Similarity, UTMOS and pitch range are level between these systems; only the error rate differs by
more than run-to-run noise. Sizes count the whole checkpoint, audio codec included (Ullim TTS 100M:
89.5M language model + 20.0M codec), as Hugging Face shows them. Every per-sentence result is in [`eval/results/`](eval/results), so
anyone can check the numbers.

### Three sizes

Same scorer and items, mean of three runs with different random seeds (100M English: one run). Speed on
one CPU thread of an Apple M5 Max, all three measured in the same session.

| Model | Size | Korean CER | English WER | Voice similarity (Korean) | UTMOS (Korean) | First audio |
|---|---|---|---|---|---|---|
| [Ullim TTS 100M](https://huggingface.co/Hanish/ullim) | 109.5M | 4.98% | 5.46% | 0.928 | 2.92 | 66 to 102 ms |
| [Ullim TTS 50M](https://huggingface.co/Hanish/ullim-50m) | 49.4M | 4.95% | 5.84% | 0.924 | 3.08 | 47 to 65 ms |
| [Ullim TTS 23M](https://huggingface.co/Hanish/ullim-23m) | 23.0M | 5.67% | 5.98% | 0.919 | 2.59 | 42 to 60 ms |

The 50M and 23M models are distilled from the same teacher with a 64-dimension bottleneck, in
stages of 100,000 steps; the 23M model also replaces the multi-step output head with a one-step
head of 0.84M. Their audio codec is Kyutai's 7M Pocket TTS codec, unchanged. Per-sentence results:
[`eval/results/ullim-50m/`](eval/results/ullim-50m), [`eval/results/ullim-23m/`](eval/results/ullim-23m).

## Other small open models with Korean

As their own model cards describe them, read on 12 December 2026. Only the first two rows were
measured with our scorer; the others are listed for orientation, not ranked.

| Model | Size | Languages | Voice cloning | Licence |
|---|---|---|---|---|
| **Ullim TTS 100M** | 109.5M | Korean, English | yes, locally, from 5 to 30 s | CC BY 4.0 |
| [seastar105/pocket-tts-korean-300m](https://huggingface.co/seastar105/pocket-tts-korean-300m) | 336.1M | Korean | yes | CC BY 4.0 |
| [OpenMOSS-Team/MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) | 0.1B, plus a 20M audio tokenizer | 20, including Korean | yes | Apache-2.0 |
| [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3) | about 99M | 31, including Korean | preset voice styles in the open weights | OpenRAIL-M |
| [KittenML/kitten-tts-2-mini](https://huggingface.co/KittenML/kitten-tts-2-mini) | 82M | 16, including Korean | not mentioned; 118 preset voices | Apache-2.0 |
| [gradium/phonon-40m-ko](https://huggingface.co/gradium/phonon-40m-ko) | 40M | Korean | through the Gradium studio | CC BY-NC 4.0 |
| [hectorandac/laura-tts-small](https://huggingface.co/hectorandac/laura-tts-small) | 15.65M | Korean, English | no (one voice) | Apache-2.0 |
| [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) | 800M total, about 100M active | 43, including Korean | yes | Apache-2.0 |

## Limits

- Not yet at human accuracy: real recordings score 0.79% on the same test.
- Mixed Korean-English sentences are the weakest case; English words inside Korean are sometimes
  mispronounced. Write loanwords in Hangul where you can.
- Names and rare words are the most common errors in both languages.
- Speech tends to be faster than the speaker in the sample, and pitch movement is slightly
  narrower than in real speech.
- The listening check so far is informal: one Korean listener, seven voices, six sentences each.
- Speed was measured on one machine (Apple M5 Max). Phones have not been measured yet.
- Only Korean and English were trained.

## Run it as a local server

Get the base code once (the realtime apps run inside its environment):

```sh
git clone https://github.com/kyutai-labs/pocket-tts vendor/pocket-tts
git -C vendor/pocket-tts checkout a4a6054
```

Put a recording of your own voice in [`voices/`](voices/README.md), then:

| What | Command | Address |
|---|---|---|
| Speech server (OpenAI-style `/v1/audio/speech`) and test page | `cd vendor/pocket-tts && uv run python ../../realtime/serve_ullim.py` | http://localhost:8765 |
| Live voice conversation with cut-in, and an OpenAI Realtime API compatible endpoint | `cd vendor/pocket-tts && uv run --with mlx-whisper --with websockets python ../../realtime/talk_ullim.py` | http://localhost:8767, `ws://localhost:8767/v1/realtime` |

The conversation app needs a language model behind any OpenAI-compatible chat endpoint
(`ULLIM_LLM`, for example a local llama.cpp, Ollama, LM Studio or vLLM server). Details, settings
and measured response times: [`realtime/API.md`](realtime/API.md).

## Train it yourself

The full pipeline (data, shared tokenizer, 336M teacher, 100M student, scoring) runs on
[Modal](https://modal.com): see [`train/README.md`](train/README.md). Training data is open:
2,277 hours of Korean speech (Emilia-YODAS Korean, CC BY 4.0 source) and about 1,000 hours of
English (HiFiTTS-2, CC BY 4.0). No output of any commercial voice service was used for training.

## Score any text-to-speech system the same way

[`eval/score.py`](eval/score.py) scores a folder of generated clips with the scorer used for every
number above, so other systems can be compared on equal terms:

```sh
python eval/score.py --items cv3ko.items.jsonl --wav-dir DIR --lang ko --out scores.json
```

`eval/build_cv3.py` builds the CV3-Eval items; `eval/gen_vendor.py` generates the same items with a
commercial speech API for comparison (preset voices only, never for training).

## Responsible use

- Clone only your own voice, or a voice whose owner gave explicit consent.
- Do not use Ullim TTS to impersonate anyone, to deceive, or to present generated speech as a real
  recording.
- Label generated speech as AI-generated where the law asks for it (for example Korea's AI Basic
  Act for realistic synthetic voice).
- The model has no built-in watermark. Consent and labelling are the user's responsibility.

## FAQ

**Does Ullim TTS need a GPU?** No. It runs in real time on a laptop CPU.

**Which languages does it speak?** Korean and English, in one model. A Korean voice can read
English and the other way round.

**How much audio does voice cloning need?** One clean recording of 5 to 30 seconds of one speaker.

**How does it compare with other open Korean text-to-speech models?** On CV3-Eval Korean, measured
with the same scorer, it makes fewer errors (4.91% CER) than the published community Korean Pocket
TTS teacher (5.73%) at about one third of its size. See the results table.

**Can I use it in a commercial product?** The weights are CC BY 4.0 (credit "Ullim TTS by Hanish
Keloth, built on Kyutai Pocket TTS") and the code is MIT. The access terms on the model page apply
to voice cloning.

## Licence and credits

- Weights: CC BY 4.0, derived from [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts)
  (CC BY 4.0); the audio codec is Kyutai's, unchanged.
- Code in this repository: MIT ([LICENSE](LICENSE)).
- Data: Emilia-YODAS Korean (filtered and aligned as
  [`seastar105/emilia-yodas-ko-filtered-pocket-tts`](https://huggingface.co/datasets/seastar105/emilia-yodas-ko-filtered-pocket-tts)),
  HiFiTTS-2, and CV3-Eval for testing.
- Pocket TTS: [arXiv:2509.06926](https://arxiv.org/abs/2509.06926).

## Cite

```bibtex
@software{keloth2026ullim,
  author = {Keloth, Hanish},
  title  = {Ullim TTS: small Korean and English text-to-speech with voice cloning},
  year   = {2026},
  url    = {https://github.com/hanishkeloth/ullim}
}
```
