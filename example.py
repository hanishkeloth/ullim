"""Speak a sentence with Ullim in a voice cloned from a short recording.

    pip install pocket-tts scipy
    python example.py --voice my_voice.wav --text "안녕하세요. 저는 울림입니다." --out hello.wav

--voice is any clean 5 to 30 second recording of one speaker (wav, mp3 or flac). Use your own
voice or one you have explicit permission to use.
"""
import argparse
import time

import scipy.io.wavfile
from pocket_tts import TTSModel

from ullim_frontend import normalise

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="hf://Hanish/ullim/ullim.yaml")
ap.add_argument("--voice", required=True)
ap.add_argument("--text", required=True)
ap.add_argument("--out", default="out.wav")
a = ap.parse_args()

model = TTSModel.load_model(config=a.config)
voice = model.get_state_for_audio_prompt(a.voice)

t0 = time.time()
audio = model.generate_audio(voice, normalise(a.text))
took = time.time() - t0

scipy.io.wavfile.write(a.out, model.sample_rate, audio.numpy())
seconds = len(audio) / model.sample_rate
print(f"{a.out}: {seconds:.2f} s of speech in {took:.2f} s ({seconds / took:.1f}x real time)")
