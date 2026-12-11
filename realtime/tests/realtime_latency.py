"""Measure how long after the speaker's last sound the answer starts, at real-time pace, through
OpenAI's Python client. Needs both local servers (8765 for the test speech, 8767 for the endpoint)."""
import asyncio, base64, json, statistics, time, urllib.request
from openai import AsyncOpenAI

def speak(text, voice="ko"):
    req = urllib.request.Request("http://localhost:8765/v1/audio/speech", data=json.dumps({"input": text, "voice": voice, "response_format": "pcm"}).encode(),
                                 headers={"content-type": "application/json"})
    pcm = urllib.request.urlopen(req, timeout=60).read()
    # trim trailing near-silence so "the speaker stopped" is where the sound really ends
    import array
    a = array.array("h"); a.frombytes(pcm[: len(pcm) // 2 * 2])
    peak = max(1, max(abs(x) for x in a)); end, start = len(a), 0
    while end > 0 and abs(a[end - 1]) < 0.03 * peak: end -= 1
    while start < end and abs(a[start]) < 0.03 * peak: start += 1
    return a[start:end].tobytes()

SILENCE = b"\x00" * 4800

async def feed(conn, pcm, mark):
    """Send speech at real-time pace, note when its last sample left, then keep sending silence."""
    for i in range(0, len(pcm), 4800):
        await conn.input_audio_buffer.append(audio=base64.b64encode(pcm[i:i + 4800]).decode())
        await asyncio.sleep(0.1)
    mark["end"] = time.perf_counter()
    for _ in range(60):
        await conn.input_audio_buffer.append(audio=base64.b64encode(SILENCE).decode())
        await asyncio.sleep(0.1)

async def turn(conn, pcm):
    mark, first, heard, text, created = {}, None, None, "", 0
    feeder = asyncio.ensure_future(feed(conn, pcm, mark))
    async for ev in conn:
        if ev.type == "response.created": created += 1
        elif ev.type == "response.output_audio.delta" and first is None:
            first = time.perf_counter() - mark["end"] if "end" in mark else -1.0     # -1: it answered before the speaker finished
        elif ev.type == "response.output_audio_transcript.delta": text += ev.delta
        elif ev.type == "conversation.item.input_audio_transcription.completed": heard = ev.transcript
        elif ev.type == "response.done": break
    feeder.cancel()
    await asyncio.sleep(0.3)
    return first, heard, text.strip(), created

async def main():
    qs = ["오늘 저녁에 뭐 먹으면 좋을까요?", "서울에서 부산까지 기차로 얼마나 걸려요?", "내일 비가 오면 뭘 하는 게 좋을까요?",
          "커피를 너무 많이 마시면 몸에 안 좋아요?", "주말에 볼 만한 영화 하나만 추천해 주세요."]
    clips = [speak(q) for q in qs]
    part1, part2 = speak("저는 내일 친구랑"), speak("강남에서 저녁을 먹기로 했어요.")
    client = AsyncOpenAI(base_url="http://localhost:8767/v1", api_key="local-test")
    async with client.realtime.connect(model="ullim-d1") as conn:
        await conn.recv()
        await conn.session.update(session={"type": "realtime", "instructions": "Answer in one or two short sentences.",
                                           "audio": {"output": {"voice": "ko"}}})
        await conn.recv()
        await asyncio.sleep(2.5)                      # the server warms the language model after session.update
        times = []
        for q, pcm in zip(qs, clips):
            first, heard, text, created = await turn(conn, pcm)
            times.append(first)
            print(f"{(first if first is not None else float('nan')):5.2f} s | heard {heard!r} {'(exact)' if heard and heard.replace(' ', '') == q.replace(' ', '') else ''} | said {text[:46]!r}")
        times = [x for x in times if x is not None]
        print(f"answer starts after the speaker's last sound: median {statistics.median(times):.2f} s, fastest {min(times):.2f}, slowest {max(times):.2f}")
        # a pause in the middle of a thought must not be taken for the end of the turn
        joined = part1 + b"\x00" * int(24000 * 2 * 0.55) + part2
        first, heard, text, created = await turn(conn, joined)
        print(f"pause inside a sentence (0.55 s): responses started {created}, heard {heard!r}, said {text[:40]!r}, answer after {first if first is None else round(first, 2)} s")
asyncio.run(main())
