"""A pause inside a sentence must not end the turn. Prints what the endpoint did."""
import asyncio, base64, json, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from realtime_latency import speak, SILENCE
from openai import AsyncOpenAI

async def main():
    part1, part2 = speak("저는 내일 친구랑"), speak("강남에서 저녁을 먹기로 했어요.")
    for gap in (0.55, 0.8):
        pcm = part1 + b"\x00" * int(24000 * 2 * gap) + part2
        client = AsyncOpenAI(base_url="http://localhost:8767/v1", api_key="local-test")
        async with client.realtime.connect(model="ullim-d1") as conn:
            await conn.recv()
            async def feed():
                for i in range(0, len(pcm), 4800):
                    await conn.input_audio_buffer.append(audio=base64.b64encode(pcm[i:i + 4800]).decode()); await asyncio.sleep(0.1)
                for _ in range(40):
                    await conn.input_audio_buffer.append(audio=base64.b64encode(SILENCE).decode()); await asyncio.sleep(0.1)
            f = asyncio.ensure_future(feed())
            seen, heard, t_end = [], [], time.perf_counter() + len(pcm) / 48000 + 5
            while time.perf_counter() < t_end:
                try:
                    ev = await asyncio.wait_for(conn.recv(), 0.5)
                except asyncio.TimeoutError:
                    continue
                if True:
                    if ev.type in ("input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "response.created", "response.done"):
                        seen.append(ev.type.split(".")[-1] + (":" + ev.response.status if ev.type == "response.done" else ""))
                    if ev.type == "conversation.item.input_audio_transcription.completed": heard.append(ev.transcript)
            f.cancel()
            print(f"gap {gap} s: heard {heard} | events {seen}")
asyncio.run(main())
