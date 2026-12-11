"""Two situations a real microphone produces: a noisy room after the speaker stops, and the
assistant's own voice coming back through the microphone while it plays."""
import array, asyncio, base64, json, random, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from realtime_latency import speak
from openai import AsyncOpenAI

def noise(seconds, rms):
    rng = random.Random(7); n = int(24000 * seconds)
    return array.array("h", (int(max(-32767, min(32767, rng.gauss(0, rms) * 32768))) for _ in range(n))).tobytes()

def mix(pcm, rms):
    a = array.array("h"); a.frombytes(pcm); b = array.array("h"); b.frombytes(noise(len(a) / 24000, rms))
    return array.array("h", (max(-32767, min(32767, x + y)) for x, y in zip(a, b))).tobytes()

async def run(conn, pcm, seconds):
    async def feed():
        for i in range(0, len(pcm), 4800):
            await conn.input_audio_buffer.append(audio=base64.b64encode(pcm[i:i + 4800]).decode()); await asyncio.sleep(0.1)
    f = asyncio.ensure_future(feed()); seen, heard, out, said = [], [], [], ""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        try: ev = await asyncio.wait_for(conn.recv(), 0.5)
        except asyncio.TimeoutError: continue
        if ev.type in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "response.done"):
            seen.append(ev.type.split(".")[-1] + (":" + ev.response.status if ev.type == "response.done" else ""))
        elif ev.type == "conversation.item.input_audio_transcription.completed": heard.append(ev.transcript)
        elif ev.type == "response.output_audio.delta": out.append(base64.b64decode(ev.delta))
        elif ev.type == "response.output_audio_transcript.delta": said += ev.delta
    f.cancel()
    return seen, heard, b"".join(out), said.strip()

async def main():
    q = speak("오늘 저녁에 뭐 먹으면 좋을까요?")
    client = AsyncOpenAI(base_url="http://localhost:8767/v1", api_key="local-test")
    ok = True
    async with client.realtime.connect(model="ullim-d1") as conn:
        await conn.recv(); await asyncio.sleep(2.5)
        # 1. room noise at a level the old fixed floor never called quiet (rms 0.012), before, during and after speech
        pcm = noise(2.0, 0.012) + mix(q, 0.012) + noise(6.0, 0.012)
        seen, heard, out, said = await run(conn, pcm, len(pcm) / 48000 + 3)
        good = "speech_stopped" in seen and "done:completed" in seen and heard and "저녁" in heard[0]
        ok &= bool(good); print(("PASS " if good else "FAIL ") + "noisy room: the turn ends and is answered", seen, heard[:1])
    async with client.realtime.connect(model="ullim-d1") as conn:
        await conn.recv(); await asyncio.sleep(1.5)
        # 1b. after the speaker stops, the room gives a short loud blip every 300 ms (a click, a breath)
        tail = b""
        for _ in range(20):
            tail += noise(0.27, 0.004) + noise(0.03, 0.08)
        t0 = time.perf_counter()
        seen, heard, out, said = await run(conn, mix(q, 0.004) + tail, len(q) / 48000 + 5)
        good = "speech_stopped" in seen and "done:completed" in seen and heard and "저녁" in heard[0] and seen.count("speech_started") == 1
        ok &= bool(good); print(("PASS " if good else "FAIL ") + "blips after speech do not keep the turn open", seen, heard[:1])
    async with client.realtime.connect(model="ullim-d1") as conn:
        await conn.recv(); await asyncio.sleep(1.0)
        # 2. its own answer comes back through the microphone while it is still playing
        seen, heard, out, said = await run(conn, q + b"\x00" * 48000, len(q) / 48000 + 3.5)
        echo = b"\x00" * 9600 + array.array("h", (x // 3 for x in array.array("h", out[: len(out) // 2 * 2]))).tobytes() + b"\x00" * 96000
        seen2, heard2, out2, said2 = await run(conn, echo, len(echo) / 48000 + 2)
        good = not said2
        ok &= good; print(("PASS " if good else "FAIL ") + "its own voice coming back is not answered", "first answer:", said[:40], "| after echo:", seen2, heard2, repr(said2[:40]))
    print("ALL PASS" if ok else "SOME FAILED")
asyncio.run(main())
