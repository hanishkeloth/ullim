"""Voices for the local servers: every recording in the voices/ folder.

Put a clean 5 to 30 second recording of one speaker there, as .wav, .flac or .mp3: your own voice,
or a voice whose owner gave you explicit consent. The file name (without extension) is the voice
name. "ko" and "en" both mean the default voice: ULLIM_VOICE if set, else the first file by name.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOICE_DIR = Path(os.environ.get("ULLIM_VOICES", str(ROOT / "voices")))


def find_voices() -> dict[str, Path]:
    files = sorted(p for p in VOICE_DIR.glob("*") if p.suffix.lower() in (".wav", ".flac", ".mp3"))
    if not files and not os.environ.get("ULLIM_VOICE"):
        raise SystemExit(f"No voice found in {VOICE_DIR}. Record 5 to 30 s of your own voice (or of someone "
                         "who agreed) and save it there as a .wav file, or set ULLIM_VOICE to a file.")
    voices = {p.stem: p for p in files}
    default = Path(os.environ["ULLIM_VOICE"]) if os.environ.get("ULLIM_VOICE") else files[0]
    voices["ko"] = voices["en"] = default
    return voices
