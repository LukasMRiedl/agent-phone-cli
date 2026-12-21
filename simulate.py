"""Talk to the assistant without WhatsApp: plays the service's role for bridge.py.

    .venv/bin/python simulate.py [recording.wav ...]

Starts an outgoing call with your config.json, plays the WAV files (mono or stereo, 16 bit, any rate) one
after the other in real time as the user's speech, and writes the assistant's voice to answers.wav.
Without files you only hear the greeting. The transcript, note and estimated cost are printed;
nothing is saved, and the agent is told not to change anything.
"""
import asyncio
import json
import struct
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soxr

HERE = Path(__file__).resolve().parent
FRAME = 960 * 2  # 60 ms of 16 kHz PCM16


def load(path):
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2:
            sys.exit(f"{path}: 16-bit WAV expected")
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, f.getnchannels())
        mono = samples.mean(axis=1).astype("<i2")
        return soxr.resample(mono, f.getframerate(), 16000).astype("<i2").tobytes()


async def main(paths):
    clips = [load(p) for p in paths]
    proc = await asyncio.create_subprocess_exec(
        sys.executable, HERE / "bridge.py", "--direction", "out", "--dry-run",
        "--reason", "A short test call to check that everything works",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    ready, hangup = asyncio.Event(), asyncio.Event()
    state = {"last_audio": 0.0, "first_audio": None}
    answers = wave.open("answers.wav", "wb")
    answers.setnchannels(1), answers.setsampwidth(2), answers.setframerate(16000)

    def send(kind, payload):
        proc.stdin.write(kind + struct.pack(">I", len(payload)) + payload)

    async def read():
        try:
            while True:
                kind, size = struct.unpack(">cI", await proc.stdout.readexactly(5))
                data = await proc.stdout.readexactly(size)
                if kind == b"A":
                    answers.writeframes(data)
                    state["last_audio"] = time.monotonic()
                    state["first_audio"] = state["first_audio"] or state["last_audio"]
                    continue
                msg = json.loads(data)
                print("event:", msg, flush=True)
                {"ready": ready, "hangup": hangup}.get(msg["event"], asyncio.Event()).set()
        except asyncio.IncompleteReadError:
            pass

    async def play(audio):
        """The user's speech in real time, then silence until the assistant has answered and is quiet for 2 s."""
        start, i = time.monotonic(), 0
        spoken = start + len(audio) / 32000
        while not hangup.is_set() and not reader.done():
            send(b"A", audio[i:i + FRAME].ljust(FRAME, b"\0"))
            i += FRAME
            await asyncio.sleep(max(0, start + i / FRAME * 0.06 - time.monotonic()))
            now = time.monotonic()
            if i < len(audio):
                state["first_audio"] = None
            elif state["first_audio"] and now - state["last_audio"] > 2 and now - spoken > 3:
                return state["first_audio"] - spoken
            elif now - spoken > 60:
                return None

    reader = asyncio.create_task(read())
    waiting = asyncio.create_task(ready.wait())
    await asyncio.wait({reader, waiting}, return_when=asyncio.FIRST_COMPLETED)
    if not ready.is_set():
        sys.exit("the bridge ended before it was ready")
    send(b"E", json.dumps({"event": "answered"}).encode())
    for label, clip in [("greeting", b""), *zip(map(str, paths), clips)]:
        delay = await play(clip)
        print(f"{label}: " + (f"voice after {delay:.2f} s" if delay is not None else "no answer"), flush=True)
    send(b"E", json.dumps({"event": "ended", "reason": "end of the simulation"}).encode())
    proc.stdin.close()
    await reader
    await proc.wait()
    answers.close()
    print("assistant's voice: answers.wav")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
