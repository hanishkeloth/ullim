"""Drive ws://localhost:8767/v1/realtime with OpenAI's own Python client, as an existing app would."""
import asyncio, base64, json, time, urllib.request
from openai import AsyncOpenAI

def speak(text, voice="ko"):
    req = urllib.request.Request("http://localhost:8765/v1/audio/speech", data=json.dumps({"input": text, "voice": voice, "response_format": "pcm"}).encode(),
                                 headers={"content-type": "application/json"})
    return urllib.request.urlopen(req, timeout=60).read()

async def send_audio(conn, pcm, silence_s=1.0):
    pcm = pcm + b"\x00" * int(24000 * 2 * silence_s)
    for i in range(0, len(pcm), 4800):                       # 100 ms pieces, sent at real-time pace x4
        await conn.input_audio_buffer.append(audio=base64.b64encode(pcm[i:i + 4800]).decode())
        await asyncio.sleep(0.025)
    return time.perf_counter()

async def collect(conn, until="response.done", t_sent=None, interrupt_with=None):
    kinds, audio, text, first, heard, status = [], 0, "", None, None, None
    async for ev in conn:
        kinds.append(ev.type)
        if ev.type == "response.output_audio.delta":
            if first is None and t_sent: first = time.perf_counter() - t_sent
            audio += len(base64.b64decode(ev.delta))
            if interrupt_with is not None and audio > 24000 * 2 * 0.5:
                pcm, interrupt_with = interrupt_with, None
                asyncio.ensure_future(send_audio(conn, pcm))
        elif ev.type == "response.output_audio_transcript.delta": text += ev.delta
        elif ev.type == "response.output_text.delta": text += ev.delta
        elif ev.type == "conversation.item.input_audio_transcription.completed": heard = ev.transcript
        elif ev.type == "error": print("  ERROR event:", ev.error.message)
        if ev.type == until:
            status = ev.response.status if until == "response.done" else None
            break
    return {"kinds": kinds, "audio_s": round(audio / 2 / 24000, 1), "text": text.strip(), "first": first, "heard": heard, "status": status}

async def main():
    q1 = speak("오늘 저녁에 뭐 먹으면 좋을까요?"); q2 = speak("아니요, 잠깐만요. 매운 음식은 빼고 추천해 주세요.")
    client = AsyncOpenAI(base_url="http://localhost:8767/v1", api_key="local-test")
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, detail)
    async with client.realtime.connect(model="ullim-d1") as conn:
        ev = await conn.recv(); check("session.created", ev.type == "session.created")
        await conn.session.update(session={"type": "realtime", "output_modalities": ["audio"], "instructions": "Answer in one short sentence.",
                                           "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": {"type": "server_vad"}},
                                                     "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "ko"}}})
        ev = await conn.recv(); check("session.updated", ev.type == "session.updated" and ev.session.audio.output.voice == "ko")
        t = await send_audio(conn, q1)
        r = await collect(conn, t_sent=t)
        order = [k for k in r["kinds"] if k in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed",
                                                "response.created", "response.output_audio.delta", "response.done")]
        dedup = [k for i, k in enumerate(order) if i == 0 or k != order[i - 1]]
        check("spoken turn: events in order", dedup == ["input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed",
                                                         "response.created", "response.output_audio.delta", "response.done"], str(dedup))
        check("spoken turn: heard, answered, audio", r["heard"] and "저녁" in r["heard"] and r["audio_s"] > 1 and r["status"] == "completed",
              f"heard={r['heard']!r} reply={r['text'][:70]!r} audio={r['audio_s']}s first audio {r['first']:.2f}s after the end of sent audio (includes 1 s of trailing silence)")
        t = await send_audio(conn, q1)
        r = await collect(conn, t_sent=t, interrupt_with=q2)
        check("cut-in: response cancelled when the caller speaks", r["status"] == "cancelled" and "input_audio_buffer.speech_started" in r["kinds"][r["kinds"].index("response.created"):],
              f"status={r['status']} audio before cut={r['audio_s']}s")
        r = await collect(conn)
        check("cut-in: new answer follows", r["status"] == "completed" and r["heard"] and "매운" in r["heard"], f"heard={r['heard']!r} reply={r['text'][:70]!r}")
        await conn.conversation.item.create(item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "방금 추천한 음식 이름만 다시 말해 주세요."}]})
        await conn.response.create(response={"output_modalities": ["text"]})
        r = await collect(conn)
        check("typed turn, text-only answer", r["status"] == "completed" and r["text"] and r["audio_s"] == 0, f"reply={r['text'][:70]!r}")
    print("ALL PASS" if ok else "SOME FAILED")
asyncio.run(main())
