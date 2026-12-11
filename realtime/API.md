# Ullim TTS local servers

Both run on your own machine's CPU. Audio is 24 kHz, mono, 16-bit, and streams while it is
generated. Voices are the recordings in `voices/` (see `voices/README.md`).

Run them from Kyutai's Pocket TTS checkout (`vendor/pocket-tts`, see the main README).

| Setting (environment) | Default | Meaning |
|---|---|---|
| `ULLIM_CONFIG` | `hf://Hanish/ullim/ullim.yaml` | model config (a local `.yaml` works too) |
| `ULLIM_VOICE` | first file in `voices/` | the default voice (`ko` and `en`) |
| `ULLIM_VOICES` | `voices/` | folder of voice recordings |
| `ULLIM_LLM` | `http://127.0.0.1:8080/v1/chat/completions` | chat endpoint for the conversation app |
| `ULLIM_LLM_MODEL`, `ULLIM_LLM_KEY` | none | sent as `model` and as a Bearer token when set |
| `ULLIM_HEAR` | `whisper` (MLX, Apple silicon) | `server` sends speech to `ULLIM_HEAR_URL` instead |
| `ULLIM_HEAR_URL` | `http://127.0.0.1:8000/v1/audio/transcriptions` | any OpenAI-compatible transcription endpoint |
| `ULLIM_TALK_PORT` | `8767` | port of the conversation app |

## Speech server (port 8765)

    cd vendor/pocket-tts && uv run python ../../realtime/serve_ullim.py

### Speak text

    curl -s http://localhost:8765/v1/audio/speech \
      -H "Content-Type: application/json" \
      -d '{"input": "안녕하세요. 오늘 회의는 오후 세 시에 시작합니다.", "voice": "ko"}' \
      -o out.wav

| Field | Values | Default |
|---|---|---|
| `input` | text in Korean, English, or both | required |
| `voice` | `ko`, `en`, or the name of any file in `voices/` | `ko` |
| `response_format` | `wav`, `pcm` (raw samples, no header) | `wav` |

Numbers, units and bracketed foreign-language glosses are prepared for speech automatically
(`ullim_frontend.py`).

### List voices

    curl -s http://localhost:8765/v1/voices

### Clone a voice from a file

    curl -s http://localhost:8765/tts \
      --form-string "text=안녕하세요, 제 목소리로 말하는 테스트입니다." \
      -F "voice_wav=@my_voice.wav" -o cloned.wav

Use a clean recording of 5 to 30 seconds. Only your own voice, or one you have consent for.

### From Python (same shape as the OpenAI speech call)

    import httpx
    with httpx.stream("POST", "http://localhost:8765/v1/audio/speech",
                      json={"input": "안녕하세요.", "voice": "ko", "response_format": "pcm"}) as r:
        for chunk in r.iter_bytes():
            ...  # 24 kHz, mono, 16-bit samples; play or buffer them

Measured on an Apple M5 Max CPU: first audio 33 to 74 ms, 4 to 11 times faster than real time.
One request is generated at a time. The page at http://localhost:8765 lets you type and listen.

## Live conversation and Realtime API (port 8767)

    cd vendor/pocket-tts
    uv run --with mlx-whisper --with websockets python ../../realtime/talk_ullim.py

It needs a language model behind an OpenAI-compatible chat endpoint (`ULLIM_LLM`), for example
llama.cpp's `llama-server` on port 8080, Ollama (`ULLIM_LLM=http://127.0.0.1:11434/v1/chat/completions`
with `ULLIM_LLM_MODEL`), LM Studio or vLLM.

- Talk page with cut-in: http://localhost:8767
- Realtime API: `ws://localhost:8767/v1/realtime`, the event protocol of OpenAI's Realtime API.

A client written for OpenAI's Realtime API connects by changing the address. With OpenAI's own
Python client:

    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url="http://localhost:8767/v1", api_key="anything")
    async with client.realtime.connect(model="ullim-100m") as conn:
        await conn.session.update(session={"type": "realtime", "output_modalities": ["audio"],
            "audio": {"input": {"turn_detection": {"type": "server_vad"}},
                      "output": {"voice": "ko"}}})
        # send microphone audio:  await conn.input_audio_buffer.append(audio=<base64 PCM>)
        # play what arrives:      event.type == "response.output_audio.delta" -> base64 PCM in event.delta

Audio both ways: 16-bit PCM, mono, 24 kHz, base64 inside JSON events.

| Supported | Notes |
|---|---|
| `session.update` | `instructions`, voice (`ko`, `en`, or a file name in `voices/`; unknown names fall back to `ko`), `turn_detection` (`server_vad`, `semantic_vad`, or `null` for manual commit), output modalities |
| `input_audio_buffer.append` / `commit` / `clear` | speech start and stop are detected on the server |
| `conversation.item.create` | typed user, assistant or system text |
| `response.create` / `response.cancel` | per-response `output_modalities: ["text"]` gives a text-only answer |
| Cut-in | when the caller starts speaking, the running answer ends with status `cancelled` |
| Server events | `session.created/updated`, `input_audio_buffer.speech_started/speech_stopped/committed`, `conversation.item.added/done`, `conversation.item.input_audio_transcription.completed`, response and audio delta events |
| Older clients | send the header `OpenAI-Beta: realtime=v1` to get the older event names (`response.audio.delta`, ...) |

Not supported yet: tool calling, WebRTC (WebSocket only), image input, usage numbers (always 0);
`conversation.item.truncate` is acknowledged but does not change the history.

How it differs from OpenAI's service: this is three steps (recognise, think, speak), not one
speech-to-speech model, and it does not hear tone of voice.

Speed (Apple M5 Max, speech fed at real speaking pace, five Korean questions,
`tests/realtime_latency.py`): the answer starts a median 0.66 to 0.88 s after the speaker's last
sound over two runs. How: 0.1 s into a pause the audio so far is recognised and the reply is
prepared without sending anything; if the person keeps talking it is dropped, if the pause holds
it is released at once. A finished sentence ends the turn after 0.35 s of quiet, an unfinished one
after 0.9 s. A Korean opening clause ("KTX를 타면", "음,") is spoken while the rest of the sentence
is still being written.

## Tests

With both servers running:

    cd vendor/pocket-tts
    uv run --no-project --python 3.12 --with "openai[realtime]" python ../../realtime/tests/realtime_test.py

`realtime_test.py` drives a spoken turn, a cut-in and a typed turn through OpenAI's client;
`realtime_latency.py` measures response times; `realtime_noise.py` checks that the app does not
answer its own voice coming back through the microphone; `realtime_pause.py` checks that a pause
inside a sentence does not end the turn.
