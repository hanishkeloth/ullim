"""Ullim talk: live voice conversation on your own machine, with cut-in.

    cd vendor/pocket-tts
    uv run --with mlx-whisper --with websockets python ../../realtime/talk_ullim.py
    open http://localhost:8767

Loop: browser microphone -> speech detection in the page -> Whisper (MLX, Apple silicon) -> a
language model behind any OpenAI-compatible chat endpoint (ULLIM_LLM, for example a local
llama.cpp, Ollama, LM Studio or vLLM server) -> sentence by sentence into Ullim -> audio back to the
page while the reply is still being written. When the person starts talking, the page stops
playback and the server drops the turn. The same server speaks OpenAI's Realtime API protocol at
ws://localhost:8767/v1/realtime (realtime/API.md).

Settings (environment): ULLIM_LLM (chat completions URL), ULLIM_LLM_MODEL, ULLIM_LLM_KEY,
ULLIM_CONFIG (model config, default the Hugging Face release), ULLIM_VOICE / ULLIM_VOICES (voice
recordings, see voices/README.md), ULLIM_HEAR=server with ULLIM_HEAR_URL (any OpenAI-compatible
transcription endpoint instead of local Whisper), ULLIM_TALK_PORT.
"""
import asyncio
import json
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ullim_frontend import normalise  # noqa: E402
from voice_files import find_voices  # noqa: E402
from pocket_tts import TTSModel  # noqa: E402

CONFIG = os.environ.get("ULLIM_CONFIG", "hf://Hanish/ullim/ullim.yaml")
PORT = int(os.environ.get("ULLIM_TALK_PORT", "8767"))
LLM_URL = os.environ.get("ULLIM_LLM", "http://127.0.0.1:8080/v1/chat/completions")
LLM_MODEL = os.environ.get("ULLIM_LLM_MODEL", "")      # sent as "model" when set
LLM_HEADERS = {"Authorization": "Bearer " + os.environ["ULLIM_LLM_KEY"]} if os.environ.get("ULLIM_LLM_KEY") else {}
STT_REPO = os.environ.get("ULLIM_STT", "mlx-community/whisper-large-v3-turbo")
VOICES: dict[str, Path] = {}   # filled from voices/ at start (realtime/voice_files.py)
MIC_RATE = 16000
MIN_SPEECH_SEC = 0.3
MAX_HISTORY = 16

SYSTEM = (
    "You are Ullim (울림), a voice companion talking out loud with one person in real time. "
    "Everything you write is spoken aloud, so write only what a person would say. "
    "Reply in the language the person just used; Korean in polite everyday speech (해요체). "
    "Sound like a warm, lively friend: short spoken sentences, natural reactions such as "
    "'아, 진짜요?', '음,', '와, 대박이네요', and real feeling carried by word choice and punctuation. "
    "Keep it to one to three short sentences unless the person asks for more. "
    "Do not address the person with a title or label such as 질문자님 or 사용자님; just talk. "
    "No lists, no markdown, no emoji, no brackets, no stage directions. "
    "The text you receive comes from speech recognition and may contain small mistakes; "
    "answer what the person most likely meant. If you were cut off, just carry on naturally "
    "from what they say next."
)

def llm_body(body: dict) -> dict:
    return {**body, "model": LLM_MODEL} if LLM_MODEL else body


SENTENCE_END = re.compile(r"(?<=[.!?…。])[\"')\]]*\s+|\n+")

app = FastAPI()
tts: TTSModel | None = None
voice_states: dict[str, object] = {}
tts_lock = threading.Lock()


# Hearing: Whisper large-v3-turbo through MLX by default (Apple silicon). ULLIM_HEAR=server sends each
# turn to any OpenAI-compatible /v1/audio/transcriptions endpoint instead (ULLIM_HEAR_URL) and falls back
# to Whisper for 30 s when it does not answer. On 24 short assistant commands spoken by Ullim, Whisper
# turbo heard 22 exactly and a 0.6B streaming recogniser 14, so Whisper stays the default.
HEAR = os.environ.get("ULLIM_HEAR", "whisper")
HEAR_URL = os.environ.get("ULLIM_HEAR_URL", "http://127.0.0.1:8000/v1/audio/transcriptions")
_hear_client = httpx.Client(timeout=10)
_hear_down_until = [0.0]


def _wav_bytes(audio: np.ndarray, rate: int) -> bytes:
    import io
    import wave
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return b.getvalue()


def hearing_name() -> str:
    return "server" if HEAR == "server" and time.time() >= _hear_down_until[0] \
        else "whisper-large-v3-turbo"


def transcribe_whisper(audio: np.ndarray, lang: str) -> tuple[str, float]:
    import mlx_whisper   # Apple silicon only; elsewhere use ULLIM_HEAR=server
    out = mlx_whisper.transcribe(
        audio, path_or_hf_repo=STT_REPO, language=None if lang == "auto" else lang,
        temperature=0.0, condition_on_previous_text=False, no_speech_threshold=0.6)
    segs = out.get("segments") or []
    no_speech = max((s.get("no_speech_prob", 0.0) for s in segs), default=1.0)
    return (out.get("text") or "").strip(), float(no_speech)


def transcribe(audio: np.ndarray, lang: str) -> tuple[str, float]:
    """Text of one stretch of 16 kHz speech, and how likely it is that nobody spoke (0 to 1)."""
    if HEAR == "server" and time.time() >= _hear_down_until[0] and len(audio):
        try:
            data = {} if lang == "auto" else {"language": lang}
            r = _hear_client.post(HEAR_URL, files={"file": ("turn.wav", _wav_bytes(audio, MIC_RATE), "audio/wav")}, data=data)
            r.raise_for_status()
            text = (r.json().get("text") or "").strip()
            return text, 0.0 if text else 1.0
        except Exception as e:
            _hear_down_until[0] = time.time() + 30      # try it again in half a minute
            print(f"hearing: {type(e).__name__} from {HEAR_URL}; using Whisper for 30 s", flush=True)
    return transcribe_whisper(audio, lang)


FIRST_CLAUSE = re.compile(r"^(.{1,24}?[,，])\s+(?=\S)", re.S)
# A Korean opening clause that ends in a connective ("KTX를 타면", "비 오는 날에는") is a place where a
# speaker pauses anyway, so it can be spoken while the rest of the sentence is still being written.
# Only clause connectives: a bare 는/은/고 is often a modifier ("오는 날") and must not be split off.
FIRST_PHRASE = re.compile(r"^(\S+(?:\s+\S+){0,4}?(?:으면|면|지만|니까|에는|로는|때는|라서|해서|어서|아서|는데|인데|ㄴ데))\s+(?=\S)")
REPLY_IN = {"ko": " Reply in Korean.", "en": " Reply in English.", "auto": ""}


def pop_sentences(buf: str, opening: bool = False) -> tuple[list[str], str]:
    """Complete sentences at the front of buf, and the unfinished rest. With opening=True a
    short first clause that ends in a comma ("아, 진짜요,") is released on its own, so the
    voice starts while the rest of the sentence is still being written."""
    done, last = [], 0
    if opening:
        m = FIRST_CLAUSE.match(buf) or FIRST_PHRASE.match(buf)
        if m and len(m.group(1)) >= 5 and not SENTENCE_END.search(m.group(1)) or \
                m and m.re is FIRST_CLAUSE and not SENTENCE_END.search(m.group(1)):
            done.append(m.group(1).strip())
            last = m.end()
    for m in SENTENCE_END.finditer(buf, last):
        piece = buf[last:m.start()].strip()
        if piece:
            done.append(piece)
        last = m.end()
    return done, buf[last:]


async def speak(text: str, voice: str, stop: threading.Event):
    """Yield 24 kHz int16 PCM chunks for one sentence, as they are generated."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    def work() -> None:
        try:
            with tts_lock:
                if stop.is_set():
                    return
                for chunk in tts.generate_audio_stream(
                        model_state=voice_states[voice], text_to_generate=normalise(text), stop=stop):
                    pcm = (chunk.clamp(-1, 1) * 32767).short().cpu().numpy().tobytes()
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
                    if stop.is_set():
                        break
        except Exception as e:  # a failed sentence must not hang the turn
            print(f"speech failed: {type(e).__name__}: {e}", flush=True)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        pcm = await queue.get()
        if pcm is None:
            return
        yield pcm


class Session:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.history: list[dict] = []
        self.lang = "ko"
        self.voice = "ko"
        self.mic = bytearray()
        self.turn = 0
        self.task: asyncio.Task | None = None
        self.stop: threading.Event | None = None

    async def send(self, **msg) -> None:
        await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    async def cancel(self) -> None:
        if self.stop is not None:
            self.stop.set()
        if self.task is not None and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
        self.task = None

    async def respond(self, turn: int, pcm: bytes | str, stop: threading.Event) -> None:
        t0 = time.perf_counter()
        if isinstance(pcm, str):           # typed instead of spoken
            text, no_speech = pcm.strip(), 0.0
        else:
            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            peak = float(np.abs(audio).max()) if len(audio) else 0.0
            text, no_speech = await asyncio.to_thread(transcribe, audio, self.lang)
            print(f"turn {turn}: {len(audio) / MIC_RATE:.1f} s of microphone audio, peak {peak:.3f}, "
                  f"heard {text!r}, no-speech {no_speech:.2f}", flush=True)
        stt_ms = int((time.perf_counter() - t0) * 1000)
        if not text or (no_speech > 0.85 and len(text) < 4):
            await self.send(type="nothing", turn=turn, reason="no words recognised")
            return
        await self.send(type="user", turn=turn, text=text, stt_ms=stt_ms)
        self.history.append({"role": "user", "content": text})
        spoken: list[str] = []
        first_text_ms = first_audio_ms = None
        try:
            body = {"messages": [{"role": "system", "content": SYSTEM + REPLY_IN[self.lang]}]
                    + self.history[-MAX_HISTORY:],
                    "stream": True, "max_tokens": 220, "temperature": 0.8}
            sentences: asyncio.Queue[str | None] = asyncio.Queue()

            async def write() -> None:
                buf, opening = "", True
                try:
                    async with httpx.AsyncClient(timeout=60) as client, \
                            client.stream("POST", LLM_URL, json=llm_body(body), headers=LLM_HEADERS) as r:
                        r.raise_for_status()
                        async for line in r.aiter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            delta = json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
                            if not delta:
                                continue
                            buf += delta
                            done, buf = pop_sentences(buf, opening)
                            for s in done:
                                opening = False
                                sentences.put_nowait(s)
                    if buf.strip():
                        sentences.put_nowait(buf.strip())
                finally:
                    sentences.put_nowait(None)

            writer = asyncio.create_task(write())
            try:
                while True:
                    sentence = await sentences.get()
                    if sentence is None:
                        break
                    if first_text_ms is None:
                        first_text_ms = int((time.perf_counter() - t0) * 1000)
                    await self.send(type="assistant", turn=turn, text=sentence)
                    async for chunk in speak(sentence, self.voice, stop):
                        if first_audio_ms is None:
                            first_audio_ms = int((time.perf_counter() - t0) * 1000)
                        await self.ws.send_bytes(struct.pack("<I", turn) + chunk)
                    spoken.append(sentence)
                await writer  # surfaces a language-model error
            finally:
                writer.cancel()
            await self.send(type="done", turn=turn, stt_ms=stt_ms, first_text_ms=first_text_ms,
                            first_audio_ms=first_audio_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"turn {turn} failed: {type(e).__name__}: {e}", flush=True)
            await self.send(type="error", turn=turn,
                            text="The language model did not answer. Is the chat server at ULLIM_LLM running?")
        finally:
            if spoken:  # history keeps what was actually said, also after a cut-in
                self.history.append({"role": "assistant", "content": " ".join(spoken)})


@app.get("/", response_class=HTMLResponse)
async def page() -> str:
    return (Path(__file__).parent / "talk.html").read_text(encoding="utf-8")


@app.get("/realtime", response_class=HTMLResponse)
async def realtime_page() -> str:
    """Test app for the realtime endpoint: microphone or typed input, event log, response times."""
    return (Path(__file__).parent / "realtime_app.html").read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "llm": LLM_URL, "stt": hearing_name()}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    s = Session(ws)
    print("page connected", flush=True)
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                s.mic.extend(msg["bytes"])
                continue
            data = json.loads(msg["text"])
            kind = data.get("type")
            if kind == "start":            # the person began to speak: drop whatever we were saying
                await s.cancel()
                s.mic = bytearray()
                print("speech started", flush=True)
            elif kind == "text" and str(data.get("text", "")).strip():
                await s.cancel()
                s.turn += 1
                s.stop = threading.Event()
                await s.send(type="turn", turn=s.turn)
                print(f"turn {s.turn}: typed {data['text']!r}", flush=True)
                s.task = asyncio.create_task(s.respond(s.turn, str(data["text"]), s.stop))
            elif kind == "log":
                print("page:", str(data.get("text", ""))[:300], flush=True)
            elif kind == "end":
                pcm, s.mic = bytes(s.mic), bytearray()
                if len(pcm) < MIN_SPEECH_SEC * MIC_RATE * 2:
                    print(f"speech too short: {len(pcm) / 2 / MIC_RATE:.2f} s", flush=True)
                    await s.send(type="nothing", turn=s.turn, reason="too short")
                    continue
                await s.cancel()
                s.turn += 1
                s.stop = threading.Event()
                await s.send(type="turn", turn=s.turn)
                s.task = asyncio.create_task(s.respond(s.turn, pcm, s.stop))
            elif kind == "discard":
                print("speech discarded by the page (too short)", flush=True)
                s.mic = bytearray()
            elif kind == "config":
                s.lang = data.get("lang", s.lang) if data.get("lang") in ("ko", "en", "auto") else s.lang
                s.voice = data.get("voice", s.voice) if data.get("voice") in voice_states else s.voice
            elif kind == "reset":
                await s.cancel()
                s.history.clear()
    except WebSocketDisconnect:
        pass
    finally:
        await s.cancel()


# ---------------------------------------------------------------- OpenAI-Realtime-compatible endpoint
# ws://localhost:8767/v1/realtime speaks the event protocol of OpenAI's Realtime API (checked against
# their docs on 2026-11-25: session.update, input_audio_buffer.*, conversation.item.*, response.*,
# audio as base64 16-bit PCM at 24 kHz), so a client written for it connects by changing the URL.
# Behind it is the same pipeline as above: speech detection, Whisper, the local language model, Ullim.
# A client that sends the header "OpenAI-Beta: realtime=v1" gets the older event names
# (response.audio.delta instead of response.output_audio.delta).
import base64  # noqa: E402
import secrets  # noqa: E402

RT_RATE = 24000
RT_FRAME = RT_RATE // 50          # 20 ms


def _rid(prefix: str) -> str:
    return prefix + "_" + secrets.token_hex(10)


_stt_lock = threading.Lock()
_stt_latest = [0]


def transcribe_latest(ticket: int, audio: np.ndarray, lang: str) -> str | None:
    """Recognise, one at a time, and only if no newer request has been made meanwhile. Prepared
    replies are started at every pause; without this, the ones already overtaken by more speech
    would queue up in front of the one that matters."""
    with _stt_lock:
        if ticket != _stt_latest[0]:
            return None
        return transcribe(audio, lang)[0]


def _to_16k(pcm24: bytes) -> np.ndarray:
    from scipy.signal import resample_poly
    x = np.frombuffer(pcm24, dtype=np.int16).astype(np.float32) / 32768.0
    return resample_poly(x, 2, 3).astype(np.float32) if len(x) else x


async def llm_sentences(messages: list[dict]):
    """The reply of the language model, one sentence at a time (the opening clause first)."""
    body = {"messages": messages, "stream": True, "max_tokens": 220, "temperature": 0.8}
    buf, opening = "", True
    async with httpx.AsyncClient(timeout=60) as client, client.stream("POST", LLM_URL, json=llm_body(body), headers=LLM_HEADERS) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            if not delta:
                continue
            buf += delta
            done, buf = pop_sentences(buf, opening)
            for sentence in done:
                opening = False
                yield sentence
    if buf.strip():
        yield buf.strip()


class Realtime:
    def __init__(self, ws: WebSocket, beta: bool):
        self.ws, self.beta = ws, beta
        self.session = {"id": _rid("sess"), "object": "realtime.session", "type": "realtime", "model": "ullim-100m",
                        "output_modalities": ["audio"], "instructions": "",
                        "audio": {"input": {"format": {"type": "audio/pcm", "rate": RT_RATE},
                                            "turn_detection": {"type": "server_vad", "threshold": 0.5,
                                                               "prefix_padding_ms": 300, "silence_duration_ms": 450,
                                                               "create_response": True, "interrupt_response": True},
                                            "transcription": {"model": hearing_name(), "language": None}},
                                  "output": {"format": {"type": "audio/pcm", "rate": RT_RATE}, "voice": "ko"}}}
        self.history: list[dict] = []
        self.buf = bytearray()          # audio of the turn being collected (24 kHz, 16-bit)
        self.pre = bytearray()          # the last moments before speech starts
        self.tail = bytearray()         # samples that do not fill a 20 ms frame yet
        self.in_speech = False
        self.run = self.quiet = 0
        self.noise = 0.004
        self.ms = 0                     # audio received so far, in milliseconds
        self.task: asyncio.Task | None = None
        self.stop: threading.Event | None = None
        self.loud = 0                   # loud frames in a row while a turn is open
        self.recent: list[float] = []   # loudness of the last 1.5 s, to follow the room's own noise
        self.play_until = 0.0           # when the client will have finished playing what was sent
        self.last_said = ""
        self.speaking_text = ""         # the answer being spoken right now, as far as it is written
        self.gate: asyncio.Event | None = None      # set while a reply is being prepared during a pause
        self.heard: str | None = None
        self.item_id = ""

    # -- helpers
    @property
    def speaking(self) -> bool:
        """True while the client is still playing our voice. Audio is sent much faster than it plays
        (1.5 s of speech goes out in 0.5 s), so this follows a clock, not the end of sending."""
        return time.monotonic() < self.play_until

    @speaking.setter
    def speaking(self, on: bool) -> None:
        if not on:
            self.play_until = 0.0

    def name(self, ga: str) -> str:
        if not self.beta:
            return ga
        return ga.replace("output_audio_transcript", "audio_transcript").replace("output_audio", "audio") \
                 .replace("output_text", "text").replace("conversation.item.added", "conversation.item.created")

    async def send(self, type_: str, **fields) -> None:
        await self.ws.send_text(json.dumps({"type": self.name(type_), "event_id": _rid("event"), **fields},
                                           ensure_ascii=False))

    @property
    def vad(self) -> dict | None:
        td = self.session["audio"]["input"].get("turn_detection")
        return td if isinstance(td, dict) and td.get("type") in ("server_vad", "semantic_vad") else None

    def voice(self) -> str:
        v = self.session["audio"]["output"].get("voice")
        return v if v in voice_states else "ko"

    def apply(self, upd: dict) -> None:
        """session.update in the current shape, and the older flat shape (voice, turn_detection, ...)."""
        if not isinstance(upd, dict):
            return
        if isinstance(upd.get("instructions"), str):
            self.session["instructions"] = upd["instructions"]
        for key in ("output_modalities", "modalities"):
            if isinstance(upd.get(key), list):
                self.session["output_modalities"] = ["audio" if "audio" in upd[key] else "text"]
        audio = upd.get("audio") if isinstance(upd.get("audio"), dict) else {}
        inp = audio.get("input") if isinstance(audio.get("input"), dict) else {}
        out = audio.get("output") if isinstance(audio.get("output"), dict) else {}
        if "turn_detection" in inp or "turn_detection" in upd:
            td = inp.get("turn_detection", upd.get("turn_detection"))
            cur = self.session["audio"]["input"]
            cur["turn_detection"] = {**(cur.get("turn_detection") or {}), **td} if isinstance(td, dict) else None
        tr = inp.get("transcription") or upd.get("input_audio_transcription")
        if isinstance(tr, dict):
            self.session["audio"]["input"]["transcription"].update({k: tr[k] for k in ("language",) if k in tr})
        voice = out.get("voice") or upd.get("voice")
        if isinstance(voice, str):
            self.session["audio"]["output"]["voice"] = voice

    # -- incoming audio and speech detection
    # To answer without a wait, work starts before the turn is known to be over: 0.16 s into a pause the
    # audio so far is recognised and the reply is prepared, with nothing sent to the client. If the
    # person keeps talking, that work is dropped. If the pause holds, the prepared reply is released at
    # once. How long the pause must hold depends on what was said: a finished sentence 0.35 s, an
    # unfinished one 0.9 s, so people are not cut off in the middle of a thought.
    SPEC_MS = 160
    DONE_MS, OPEN_MS = 350, 900
    FINISHED = re.compile(r"([.?!。？！]|요|니다|습니까|까요|죠|네요|어요|아요|에요|예요|해|야|지|다|어|아|래|네|까|니)[\"')\]]*$")

    async def audio_in(self, pcm: bytes) -> None:
        self.tail.extend(pcm)
        vad = self.vad
        while len(self.tail) >= RT_FRAME * 2:
            frame = bytes(self.tail[: RT_FRAME * 2])
            del self.tail[: RT_FRAME * 2]
            self.ms += 20
            if vad is None:                       # the client decides when a turn ends (commit)
                self.buf.extend(frame)
                continue
            x = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(x * x)))
            # The room's noise is the quietest moment of the last 1.5 s, followed all the time, also
            # during speech. A fixed floor left the turn open for ever once a microphone's automatic
            # gain lifted the background above it (seen 2026-11-25: "Hearing you" for 30 s).
            self.recent.append(rms)
            if len(self.recent) > 75:
                del self.recent[0]
            if len(self.recent) >= 25:
                self.noise = 0.9 * self.noise + 0.1 * min(self.recent)
            thr = max(0.006, self.noise * 3) * (0.5 + float(vad.get("threshold", 0.5)))
            if self.speaking:
                thr *= 2.2
            if not self.in_speech:
                pad = int(vad.get("prefix_padding_ms", 300)) * RT_RATE // 1000 * 2
                self.pre.extend(frame)
                del self.pre[: max(0, len(self.pre) - pad)]
                self.run = self.run + 1 if rms > thr else 0
                if self.run >= (12 if self.speaking else 4):
                    self.in_speech, self.quiet, self.run, self.loud = True, 0, 0, 4
                    # began while our own voice was playing, or in the second after it ended
                    self.over_voice = time.monotonic() < self.play_until + 1.0
                    self.buf = bytearray(self.pre)
                    self.pre = bytearray()
                    self.item_id = _rid("item")
                    await self.send("input_audio_buffer.speech_started",
                                    audio_start_ms=max(0, self.ms - len(self.buf) // 48), item_id=self.item_id)
                    if vad.get("interrupt_response", True):
                        await self.cancel()
                continue
            self.buf.extend(frame)
            # Three kinds of frame while a turn is open. Clearly quiet (under 0.6 of the speech level)
            # counts toward the pause. Sound that lasts four frames in a row (80 ms) is speech again and
            # ends the pause. A shorter burst is a click, a breath or room noise: it neither counts as
            # quiet nor ends the pause. With a real microphone such bursts came every few hundred
            # milliseconds; treating each as speech kept the turn open (seen 2026-11-25).
            low = rms < thr * 0.6
            self.loud = 0 if low else self.loud + 1
            if self.loud >= 4:
                if self.quiet * 20 >= self.SPEC_MS and self.gate is not None and not self.gate.is_set():
                    print(f"realtime: speech resumed after {self.quiet * 20} ms, prepared reply dropped (heard {self.heard!r})", flush=True)
                    await self.cancel()             # the person went on talking: drop the prepared reply
                self.quiet = 0
            elif low:
                self.quiet += 1
            quiet_ms = self.quiet * 20
            can_answer = bool(vad.get("create_response", True))
            if can_answer and quiet_ms >= self.SPEC_MS and self.gate is None \
                    and len(self.buf) >= MIN_SPEECH_SEC * RT_RATE * 2:
                self.gate, self.heard = asyncio.Event(), None
                self.stop = threading.Event()
                self.task = asyncio.create_task(self._respond(self.stop, {}, gate=self.gate, pcm=bytes(self.buf),
                                                              item_id=self.item_id))
            limit = int(vad.get("silence_duration_ms", 450))
            if self.gate is not None:
                # Judge by the words once they are recognised; until then wait, so that a short pause
                # in the middle of a thought is not taken for the end of the turn.
                limit = self.OPEN_MS if self.heard is None or not self.FINISHED.search(self.heard.strip()) \
                    else self.DONE_MS
            if len(self.buf) > 30 * RT_RATE * 2:          # nobody speaks for 30 s without a pause
                quiet_ms = limit
            if quiet_ms >= limit:
                print(f"realtime: turn ended after {quiet_ms} ms of quiet (limit {limit}, heard {self.heard!r}, "
                      f"prepared {self.gate is not None}, {len(self.buf) / 2 / RT_RATE:.1f} s of audio)", flush=True)
                self.in_speech = False
                await self.send("input_audio_buffer.speech_stopped", audio_end_ms=self.ms, item_id=self.item_id)
                if self.gate is not None and self.task is not None and not self.task.done():
                    self.buf = bytearray()
                    await self._announce_user(self.item_id)
                    self.gate.set()                 # release the reply that was prepared during the pause
                    self.gate = None
                else:
                    self.gate = None
                    await self.commit(self.item_id, respond=can_answer)

    async def _announce_user(self, item_id: str) -> None:
        await self.send("input_audio_buffer.committed", previous_item_id=None, item_id=item_id)
        item = {"id": item_id, "object": "realtime.item", "type": "message", "status": "completed", "role": "user",
                "content": [{"type": "input_audio", "transcript": None}]}
        await self.send("conversation.item.added", previous_item_id=None, item=item)
        await self.send("conversation.item.done", previous_item_id=None, item=item)

    async def commit(self, item_id: str | None = None, respond: bool = False) -> None:
        pcm, self.buf = bytes(self.buf), bytearray()
        item_id = item_id or _rid("item")
        if len(pcm) < MIN_SPEECH_SEC * RT_RATE * 2:
            if not respond:
                await self.error("input_audio_buffer_commit_empty", "The audio buffer is too small to commit.")
            return
        await self._announce_user(item_id)
        self.history.append({"role": "user", "content": None, "audio": pcm, "item_id": item_id})
        if respond:
            await self.respond()

    # -- answering
    async def cancel(self) -> None:
        if self.stop is not None:
            self.stop.set()
        if self.task is not None and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
        self.task = None
        self.gate = None
        self.play_until = 0.0        # the client stops playback when the person speaks

    async def respond(self, override: dict | None = None) -> None:
        await self.cancel()
        self.stop = threading.Event()
        self.task = asyncio.create_task(self._respond(self.stop, override or {}))

    async def error(self, code: str, message: str) -> None:
        await self.send("error", error={"type": "invalid_request_error", "code": code, "message": message, "param": None})

    @staticmethod
    def _plain(t: str) -> str:
        return re.sub(r"[^0-9a-z가-힣]", "", t.lower())

    def _is_echo(self, heard: str) -> bool:
        """What was heard while our voice was playing is our own sentence or a piece of it. The
        recogniser does not spell the echo exactly as we wrote it (샤브샤브 comes back as 샤부샤부),
        so the comparison allows differences; a tiny fragment heard over our voice counts as echo too."""
        import difflib
        h, said = self._plain(heard), self._plain(self.speaking_text or self.last_said)
        if len(h) < 4:
            return True
        if len(said) < 4:
            return False
        if h in said or said in h:
            return True
        best = difflib.SequenceMatcher(None, h, said, autojunk=False).ratio()
        for i in range(0, max(1, len(said) - len(h) + 1), 2):          # a piece of the sentence
            best = max(best, difflib.SequenceMatcher(None, h, said[i:i + len(h)], autojunk=False).ratio())
        return best >= 0.6

    def system_prompt(self) -> str:
        return SYSTEM + ("\n\n" + self.session["instructions"] if self.session["instructions"] else "")

    async def warm(self) -> None:
        """Have the language model read the instructions now, so the first turn does not pay for it."""
        try:
            async with httpx.AsyncClient(timeout=30) as c:
                await c.post(LLM_URL, headers=LLM_HEADERS, json=llm_body({"messages": [{"role": "system", "content": self.system_prompt()},
                                                         {"role": "user", "content": "안녕하세요"}], "max_tokens": 1}))
        except Exception:
            pass

    async def _respond(self, stop: threading.Event, override: dict, gate: asyncio.Event | None = None,
                       pcm: bytes | None = None, item_id: str | None = None) -> None:
        """One answer. With `gate`, everything is prepared but held back until the gate opens; if the
        task is cancelled before that, nothing was sent and nothing is kept."""
        rid, out_id = _rid("resp"), _rid("item")
        mods = override.get("output_modalities") or override.get("modalities") or self.session["output_modalities"]
        want_audio = "audio" in mods
        part_type = ("audio" if self.beta else "output_audio") if want_audio else ("text" if self.beta else "output_text")
        resp = {"id": rid, "object": "realtime.response", "status": "in_progress", "status_details": None, "output": [],
                "output_modalities": ["audio" if want_audio else "text"], "usage": None}
        item = {"id": out_id, "object": "realtime.item", "type": "message", "status": "in_progress", "role": "assistant", "content": []}
        ids = {"response_id": rid, "item_id": out_id, "output_index": 0, "content_index": 0}
        queue: asyncio.Queue = asyncio.Queue()

        async def pump() -> None:
            if gate is not None:
                await gate.wait()
            while True:
                ev = await queue.get()
                if ev is None:
                    return
                if ev[0] == "response.output_audio.delta":
                    now = time.monotonic()
                    self.play_until = max(now, self.play_until) + len(ev[1]["delta"]) * 3 / 4 / 2 / RT_RATE
                await self.send(ev[0], **ev[1])

        def emit(type_: str, **fields) -> None:
            queue.put_nowait((type_, fields))

        sender = asyncio.create_task(pump())
        spoken: list[str] = []
        user_entry = None
        status = "completed"
        emit("response.created", response=resp)
        try:
            lang = self.session["audio"]["input"]["transcription"].get("language") or "auto"
            if pcm is not None:                    # prepared during the pause: this turn is not in the history yet
                _stt_latest[0] += 1
                text = await asyncio.to_thread(transcribe_latest, _stt_latest[0], _to_16k(pcm), lang)
                if text is None:                   # overtaken by more speech
                    raise asyncio.CancelledError
                if getattr(self, "over_voice", False) and self._is_echo(text):
                    print(f"realtime: ignored our own voice coming back through the microphone: {text!r}", flush=True)
                    text = ""
                self.heard = text
                user_entry = {"role": "user", "content": text, "item_id": item_id}
                emit("conversation.item.input_audio_transcription.completed", item_id=item_id, content_index=0, transcript=text)
            for h in self.history:                 # spoken turns committed by the client
                if h["role"] == "user" and h.get("content") is None:
                    # The audio is dropped only once its text is in place: a turn cancelled in the
                    # middle of recognition must be recognisable again by the next answer.
                    said = ""
                    if h.get("audio"):
                        said, _ = await asyncio.to_thread(transcribe, _to_16k(h["audio"]), lang)
                    h["content"] = said
                    h.pop("audio", None)
                    emit("conversation.item.input_audio_transcription.completed", item_id=h["item_id"],
                         content_index=0, transcript=said)
            system = self.system_prompt()
            if isinstance(override.get("instructions"), str):
                system += "\n\n" + override["instructions"]
            turns = self.history[-MAX_HISTORY:] + ([user_entry] if user_entry else [])
            msgs = [{"role": "system", "content": system}] + \
                   [{"role": h["role"], "content": h["content"]} for h in turns if h.get("content")]
            emit("response.output_item.added", response_id=rid, output_index=0, item=item)
            emit("conversation.item.added", previous_item_id=None, item=item)
            emit("response.content_part.added", **ids,
                 part={"type": part_type, "transcript": ""} if want_audio else {"type": part_type, "text": ""})
            if not (user_entry and not user_entry["content"]):          # nothing was said: no reply to make
                async for sentence in llm_sentences(msgs):
                    piece = sentence + " "
                    if want_audio:
                        self.speaking_text = " ".join(spoken + [sentence])
                        emit("response.output_audio_transcript.delta", **ids, delta=piece)
                        async for chunk in speak(sentence, self.voice(), stop):
                            emit("response.output_audio.delta", **ids, delta=base64.b64encode(chunk).decode())
                    else:
                        emit("response.output_text.delta", **ids, delta=piece)
                    spoken.append(sentence)
        except asyncio.CancelledError:
            status = "cancelled"
        except Exception as e:
            status = "failed"
            print(f"realtime response failed: {type(e).__name__}: {e}", flush=True)
            emit("error", error={"type": "server_error", "code": "server_error", "param": None,
                                 "message": "The language model did not answer. Is the chat server at ULLIM_LLM running?"})
        released = gate is None or gate.is_set()
        if not released:                           # dropped before anyone heard it: leave no trace
            sender.cancel()
            raise asyncio.CancelledError
        if user_entry is not None:
            self.history.append(user_entry)
        text = " ".join(spoken)
        part = {"type": part_type, "transcript": text} if want_audio else {"type": part_type, "text": text}
        item = {**item, "status": "completed" if status == "completed" else "incomplete", "content": [part]}
        if spoken:
            self.history.append({"role": "assistant", "content": text, "item_id": out_id})
            self.last_said = text
        self.speaking_text = ""
        if status == "cancelled":                  # cut in: what is still queued is not worth sending
            while not queue.empty():
                queue.get_nowait()
        if want_audio:
            emit("response.output_audio.done", **ids)
            emit("response.output_audio_transcript.done", **ids, transcript=text)
        else:
            emit("response.output_text.done", **ids, text=text)
        emit("response.content_part.done", **ids, part=part)
        emit("response.output_item.done", response_id=rid, output_index=0, item=item)
        emit("conversation.item.done", previous_item_id=None, item=item)
        emit("response.done", response={**resp, "status": status, "output": [item],
                                        "usage": {"total_tokens": 0, "input_tokens": 0, "output_tokens": 0}})
        queue.put_nowait(None)
        try:
            await asyncio.shield(sender)
        except (asyncio.CancelledError, Exception):
            pass
        if status == "cancelled":
            raise asyncio.CancelledError

    # -- the event loop of one connection
    async def serve(self) -> None:
        await self.send("session.created", session=self.session)
        asyncio.ensure_future(self.warm())
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("text") is None:
                continue
            try:
                ev = json.loads(msg["text"])
                kind = ev.get("type")
            except (ValueError, AttributeError):
                await self.error("invalid_json", "Events must be JSON objects.")
                continue
            if kind == "session.update":
                self.apply(ev.get("session"))
                await self.send("session.updated", session=self.session)
                asyncio.ensure_future(self.warm())
            elif kind == "input_audio_buffer.append":
                try:
                    await self.audio_in(base64.b64decode(ev.get("audio") or ""))
                except (ValueError, TypeError):
                    await self.error("invalid_audio", "audio must be base64 16-bit PCM at 24 kHz.")
            elif kind == "input_audio_buffer.commit":
                await self.commit()
            elif kind == "input_audio_buffer.clear":
                self.buf, self.in_speech = bytearray(), False
                await self.send("input_audio_buffer.cleared")
            elif kind == "conversation.item.create":
                it = ev.get("item") if isinstance(ev.get("item"), dict) else {}
                text = " ".join(str(c.get("text") or c.get("transcript") or "") for c in it.get("content") or []
                                if isinstance(c, dict)).strip()
                role = it.get("role") if it.get("role") in ("user", "assistant", "system") else "user"
                item = {"id": it.get("id") or _rid("item"), "object": "realtime.item", "type": "message",
                        "status": "completed", "role": role, "content": it.get("content") or []}
                if text:
                    self.history.append({"role": role, "content": text, "item_id": item["id"]})
                await self.send("conversation.item.added", previous_item_id=None, item=item)
                await self.send("conversation.item.done", previous_item_id=None, item=item)
            elif kind == "response.create":
                await self.respond(ev.get("response") if isinstance(ev.get("response"), dict) else None)
            elif kind == "response.cancel":
                await self.cancel()
            elif kind == "conversation.item.truncate":
                await self.send("conversation.item.truncated", item_id=ev.get("item_id"),
                                content_index=ev.get("content_index", 0), audio_end_ms=ev.get("audio_end_ms", 0))
            else:
                await self.error("unknown_event", f"Event type {str(kind)[:60]!r} is not supported.")


@app.websocket("/v1/realtime")
async def realtime_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    rt = Realtime(ws, beta="realtime=v1" in (ws.headers.get("openai-beta") or ""))
    try:
        await rt.serve()
    except WebSocketDisconnect:
        pass
    finally:
        await rt.cancel()


def main() -> None:
    global tts
    t0 = time.time()
    VOICES.update(find_voices())
    tts = TTSModel.load_model(config=CONFIG)
    for name, path in VOICES.items():
        voice_states[name] = tts.get_state_for_audio_prompt(path)
    for _ in tts.generate_audio_stream(model_state=voice_states["ko"], text_to_generate="안녕하세요."):
        pass
    transcribe(np.zeros(MIC_RATE, dtype=np.float32), "ko")  # loads the recognizer before the first turn
    print(f"ready in {time.time() - t0:.1f} s: http://localhost:{PORT}", flush=True)
    uvicorn.run(app, host="localhost", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
