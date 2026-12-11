"""Local streaming speech server and test page for Ullim 100M (Korean + English) on this machine's CPU.

    cd vendor/pocket-tts && uv run python ../../realtime/serve_ullim.py
    open http://localhost:8765

Uses the base repo's streaming server and page unchanged, with two additions: the text
front end (ullim_frontend.py) runs on every request, and the voices are the recordings in
voices/ (see voices/README.md). ULLIM_CONFIG picks the model (default: the Hugging Face release).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ullim_frontend import normalise  # noqa: E402
from voice_files import find_voices  # noqa: E402
from pocket_tts import main  # noqa: E402

CONFIG = os.environ.get("ULLIM_CONFIG", "hf://Hanish/ullim/ullim.yaml")
PORT = 8765
DEFAULT_TEXT = "안녕하세요. 저는 울림입니다. 지금 이 컴퓨터 안에서 바로 말하고 있어요."

_generate = main.generate_data_with_state


def generate_with_front_end(text, model_state, teacher_force_previous_chunk=False):
    spoken = normalise(text)
    if spoken != text:
        print(f"front end: {text!r} -> {spoken!r}", flush=True)
    return _generate(spoken, model_state, teacher_force_previous_chunk)


main.generate_data_with_state = generate_with_front_end
main.get_default_text_for_language = lambda origin: DEFAULT_TEXT


# ---------------------------------------------------------------- test API (OpenAI speech shape)
#   POST /v1/audio/speech  {"input": "...", "voice": "ko", "response_format": "wav" | "pcm"}
#   GET  /v1/voices
# Audio streams while it is generated: 24 kHz, mono, 16-bit. "pcm" is the raw samples without
# a header. The stock POST /tts (form fields text, voice_wav) stays for cloning from a file.
import threading  # noqa: E402

from fastapi import HTTPException  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

VOICE_FILES = find_voices()
_voice_states: dict = {}
_speak_lock = threading.Lock()   # the model generates one request at a time


class SpeechRequest(BaseModel):
    input: str
    voice: str = "ko"
    model: str = "ullim-100m"
    response_format: str = "wav"


def _voice(name: str):
    if name not in VOICE_FILES:
        raise HTTPException(status_code=400, detail=f"unknown voice {name!r}; use one of {sorted(VOICE_FILES)}")
    if name not in _voice_states:
        _voice_states[name] = main._loaded_model().get_state_for_audio_prompt(VOICE_FILES[name])
    return _voice_states[name]


@main.web_app.get("/v1/voices")
def voices() -> dict:
    return {"voices": sorted(VOICE_FILES), "sample_rate": 24000, "model": "ullim-100m",
            "note": "voices from the voices/ folder; clone another voice with POST /tts and voice_wav"}


@main.web_app.post("/v1/audio/speech")
def speech(req: SpeechRequest) -> StreamingResponse:
    if not req.input.strip():
        raise HTTPException(status_code=400, detail="input is empty")
    if req.response_format not in ("wav", "pcm"):
        raise HTTPException(status_code=400, detail="response_format must be wav or pcm")
    state = _voice(req.voice)

    def wav():
        with _speak_lock:
            yield from main.generate_data_with_state(req.input, state)

    def pcm():
        with _speak_lock:
            for chunk in main._loaded_model().generate_audio_stream(
                    model_state=state, text_to_generate=normalise(req.input)):
                yield (chunk.clamp(-1, 1) * 32767).short().cpu().numpy().tobytes()

    if req.response_format == "pcm":
        return StreamingResponse(pcm(), media_type="audio/pcm",
                                 headers={"X-Sample-Rate": "24000", "X-Channels": "1"})
    return StreamingResponse(wav(), media_type="audio/wav")

if __name__ == "__main__":
    voice = sys.argv[1] if len(sys.argv) > 1 else str(VOICE_FILES["ko"])
    main.serve(host="localhost", port=PORT, reload=False, language=None,
               config=CONFIG, default_voice=voice, quantize=False)
