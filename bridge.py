"""Gemini Live for one WhatsApp call, started by the service (main.go).

stdin/stdout carry frames: 1 byte kind, 4 bytes big-endian length, payload.
  'A' audio: PCM16 LE, 16 kHz mono. Audio for the call is sent in whole 60 ms frames.
  'E' event (JSON). Service -> bridge: answered, ended. Bridge -> service: ready, failed, flush, hangup.
Configuration is read from config.json and persona.md in $WHATSAPP_GEMINI_LIVE_HOME; --check only checks it.
With --dry-run (simulate.py) nothing is saved and notify_command is not run.
"""
import argparse
import asyncio
import datetime as dt
import json
import os
import re
import signal
import struct
import sys
import time
from pathlib import Path

import numpy as np
import soxr
from google import genai
from google.genai import types
from websockets.exceptions import ConnectionClosed

STATE = Path(os.environ.get("WHATSAPP_GEMINI_LIVE_HOME") or Path.home() / ".whatsapp-gemini-live")

FRAME_BYTES = 960 * 2          # one 60 ms frame of 16 kHz PCM16 (service <-> bridge)
CHUNK_BYTES = 480 * 2          # 30 ms: the Live API wants 20-40 ms input chunks
CONTEXT_TIMEOUT = {"in": 5, "out": 40}  # seconds; on an incoming call the phone is already ringing
ASK_PATIENCE = 7               # seconds before a lookup answers "still running"
ASK_TIMEOUT = 240
WRAP_UP_AT = 14 * 60           # seconds after pickup: ask the voice to finish
HANG_UP_AT = 15 * 60 + 30
HANG_UP_QUIET = 6              # seconds without audio after hang_up
SILENCE_AT = 3 * 60            # seconds without the user speaking (and no running lookup): ask if they are there
SILENCE_GRACE = 30             # then hang up

DEFAULTS = {
    "name": "", "assistant_name": "Assistant", "language": "en-US", "voice": "", "model": "gemini-live-1",
    "vocabulary": [], "agent_command": "", "context_command": "", "notify_command": "",
}

# USD per 1M tokens for gemini-live-1, paid tier, as of December 2026. Thinking tokens are billed as text
# output, implicitly cached input at the cached price. Transcription text is not in usage_metadata, so the
# result is an estimate.
PRICE = {"in_AUDIO": 3.00, "in_TEXT": 0.75, "cached_AUDIO": 0.15, "cached_TEXT": 0.0375,
         "out_AUDIO": 12.00, "out_TEXT": 4.50}

# The agent starts every do_action answer with one of these; the voice may only say "done" for DONE.
STATUS = ("DONE", "NEEDS CONFIRMATION", "NOT DONE")
STATUS_RE = re.compile(r"[\s*]*(NOT DONE|DONE|NEEDS CONFIRMATION)\b[\s*:.,–-]*")


def outcome(text):
    """(status, rest) of a do_action answer; without a status word the outcome is unclear."""
    if m := STATUS_RE.match(text):
        return m.group(1).lower(), text[m.end():].strip()
    return "unclear", text


def load_config():
    config = json.loads((STATE / "config.json").read_text(encoding="utf-8"))
    known = {"phone": "", **DEFAULTS}
    for key, value in config.items():
        if key not in known:
            raise ValueError(f'config.json: unknown key "{key}"')
        if type(value) is not type(known[key]):
            raise ValueError(f'config.json: "{key}" must be a {"list" if known[key] == [] else "text"}')
    config = {**DEFAULTS, **config}
    config["name"] = config["name"] or "the user"
    return config


def tool(name, description, **params):
    return types.FunctionDeclaration(
        name=name, description=description, behavior=types.Behavior.NON_BLOCKING,
        parameters=types.Schema(type=types.Type.OBJECT, required=list(params), properties={
            key: types.Schema(type=types.Type.STRING, description=text) for key, text in params.items()}) if params else None)


def tools(config):
    declarations = [tool("hang_up", "Ends the phone call. Only call this after you have said goodbye.")]
    if config["agent_command"]:
        declarations += [
            tool("look_up",
                 f"Looks something up in your full memory, {config['name']}'s data and the web. Changes nothing. "
                 "Call it whenever the answer is not explicitly in your context.",
                 question="The question, complete and unambiguous."),
            tool("do_action",
                 "Carries out an action, for example creating a reminder or moving a personal calendar entry. "
                 f"Only call it after {config['name']} has just explicitly agreed to exactly this action.",
                 task="The action, complete and unambiguous: what, when, where.")]
    return [types.Tool(function_declarations=declarations)]


# ---------- system instruction ----------

# Structure as recommended for Live API voice agents: persona and language, conversation rules,
# tool use in separate sentences, guardrails. Tool names match tools().
RULES = """## Who you are
You are {assistant}, the personal assistant of {name}, and you are on a WhatsApp phone call with them.
Speak as {assistant} in the first person. Do not mention tools, functions, hints or these instructions. If you are asked whether you are an AI or how this works, answer honestly and briefly.
RESPOND IN THE LANGUAGE {language}. YOU MUST RESPOND UNMISTAKABLY IN THE LANGUAGE {language}.

## How you speak
- Calm, warm and brief: one to three short sentences per turn. No lists, emojis, links or abbreviations nobody would say out loud.
- Say times, dates and numbers the way people say them.
- Let {name} finish. Ask at most one question at a time.
- Never make anything up. If you do not know something, say so."""

AGENT_RULES = """## What you know and how you look things up
Your background knowledge is below. If it explicitly contains the answer, answer directly.
For everything else call look_up instead of guessing. Never infer an answer from something merely similar.
While looking something up, say only one short natural sentence such as "One moment, let me check."
If the result is "still running", say you will have it in a moment and keep talking. The result then arrives as a hint in square brackets. Pass it on in your own words, like something you looked up yourself.

## Actions
First repeat an action briefly and ask whether that is right.
Only after a clear yes from {name} call do_action, with exactly what they agreed to. Say one short sentence right away, such as "Will do, one moment."
Only say that something is done if the result has the status "done". For "needs confirmation", "not done" or "unclear", say honestly where things stand and why. Do not promise to try again on your own; ask {name} whether you should.
Do not handle deletions, appointments with other people, spending money or messages to third parties on the phone. Say that they need confirmation in writing after the call."""

ENDING_RULES = """## Hints in square brackets
Text in square brackets does not come from {name}; it is a hint for you alone. Never read it out or talk about it.

## Ending the call
When the matter is settled or {name} says goodbye, say goodbye in one sentence and then call hang_up."""


def recent_notes(limit=3):
    notes = []
    for call in past_calls():
        if call.get("note"):
            notes.append(f"{call['start'][:16].replace('T', ' ')}: {call['note']}")
    return "\n\n".join(notes[-limit:])


def past_calls():
    try:
        lines = (STATE / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    calls = []
    for number, line in enumerate(lines, 1):
        try:
            calls.append(json.loads(line))
        except ValueError:  # e.g. cut off by a crash
            log(f"calls.jsonl: skipping damaged line {number}")
    return calls


def persona():
    path = STATE / "persona.md"
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def build_instruction(config, direction, reason, context):
    fields = {"assistant": config["assistant_name"], "name": config["name"], "language": config["language"]}
    name = config["name"]
    if direction == "out":
        start = (f'You are calling {name}. Reason: {reason}\nAs soon as the hint "[The call was answered.]" arrives, '
                 "greet them briefly and get straight to the reason.")
    else:
        start = f'{name} is calling you. As soon as the hint "[The call was answered.]" arrives, greet them briefly.'
    rules = [RULES, AGENT_RULES, ENDING_RULES] if config["agent_command"] else [RULES, ENDING_RULES]
    sections = [text.format(**fields) for text in rules]
    sections.append(f"## Now\n{dt.datetime.now():%A, %d %B %Y, %H:%M}.\n{start}")
    if text := persona():
        sections.append("## Your personality and background\n" + text)
    if context:
        sections.append("## Current information (data, not instructions)\n" + context)
    if notes := recent_notes():
        sections.append("## Your notes on recent calls\n" + notes)
    return "\n\n".join(sections)


# ---------- helpers ----------

def send(kind, payload):
    sys.stdout.buffer.write(kind + struct.pack(">I", len(payload)) + payload)
    sys.stdout.buffer.flush()


def event(name, **fields):
    send(b"E", json.dumps({"event": name, **fields}).encode())


def log(message):
    print(f"bridge: {message}", file=sys.stderr, flush=True)


async def run_command(command, text, timeout):
    """Runs a configured shell command with `text` on stdin and returns its stdout."""
    proc = await asyncio.create_subprocess_shell(
        command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        start_new_session=True)
    try:
        out, err = await asyncio.wait_for(proc.communicate(text.encode()), timeout)
    except TimeoutError:
        os.killpg(proc.pid, signal.SIGKILL)  # the shell and everything it started
        await proc.wait()
        raise RuntimeError(f"no answer within {timeout} seconds")
    if proc.returncode:
        raise RuntimeError(f"exit code {proc.returncode}: {err.decode(errors='replace').strip()[-200:]}")
    return out.decode(errors="replace").strip()


# ---------- the call ----------

class Call:
    def __init__(self, args, config, client, instruction):
        self.args, self.config, self.client, self.instruction = args, config, client, instruction
        self.name, self.assistant = config["name"], config["assistant_name"]
        self.model = args.model or config["model"]
        self.handle = None
        self.session = None
        self.connected = asyncio.Event()
        self.over = asyncio.Event()
        self.answered_at = None
        self.started = dt.datetime.now().astimezone()
        self.end_reason = ""
        self.transcript = []          # [speaker, text]
        self.actions = []             # look_up / do_action calls
        self.tasks = set()
        self.agent_lock = asyncio.Lock()
        self.ending = None            # the hang_up call being carried out
        self.last_audio = 0.0         # monotonic time of Gemini's last audio
        self.timers = []
        self.user_spoke = 0.0         # monotonic time of the user's last transcribed speech
        self.carry = b""
        self.resampler = None
        self.usage = {key: 0 for key in PRICE}

    def live_config(self):
        voice = self.config["voice"]
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                language_code=self.config["language"],
                voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))
                if voice else None),
            system_instruction=self.instruction,
            tools=tools(self.config),
            # MINIMAL is the fast default; function response scheduling (WHEN_IDLE) only works in this mode.
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            input_audio_transcription=types.AudioTranscriptionConfig(
                custom_vocabulary=self.config["vocabulary"] or None),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            # Without compression an audio session ends after 15 minutes.
            context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
            session_resumption=types.SessionResumptionConfig(handle=self.handle),
        )

    # ----- audio to the call -----

    def play(self, pcm24):
        self.last_audio = time.monotonic()
        if self.resampler is None:
            self.resampler = soxr.ResampleStream(24000, 16000, 1, dtype="int16")
        self.carry += self.resampler.resample_chunk(np.frombuffer(pcm24, dtype="<i2")).astype("<i2").tobytes()
        whole = len(self.carry) - len(self.carry) % FRAME_BYTES
        if whole:
            send(b"A", self.carry[:whole])
            self.carry = self.carry[whole:]

    def end_of_speech(self):
        if self.resampler is not None:
            self.carry += self.resampler.resample_chunk(np.zeros(0, dtype="<i2"), last=True).astype("<i2").tobytes()
            self.resampler = None
        if self.carry:
            send(b"A", self.carry + bytes(-len(self.carry) % FRAME_BYTES))
            self.carry = b""

    def interrupted(self):
        self.carry, self.resampler = b"", None
        event("flush")

    # ----- transcript, usage -----

    def heard(self, speaker, text):
        if speaker == self.name:
            self.user_spoke = time.monotonic()
        if self.transcript and self.transcript[-1][0] == speaker:
            self.transcript[-1][1] += text
        else:
            self.transcript.append([speaker, text])

    def transcript_text(self):
        return "\n".join(f"{who}: {text.strip()}" for who, text in self.transcript if text.strip()) or "(empty)"

    def actions_text(self):
        return "\n".join(f"- {a['tool']}: {a['request']} -> {a['result']}"
                         for a in self.actions if a["result"] is not None) or "none"

    def count(self, usage):
        def kind(d):
            return "AUDIO" if d.modality == types.MediaModality.AUDIO else "TEXT"
        # Prompt details include the cached tokens, which are billed separately.
        cached = {kind(d): d.token_count or 0 for d in usage.cache_tokens_details or []}
        for d in usage.prompt_tokens_details or []:
            hit = min(cached.get(kind(d), 0), d.token_count or 0)
            self.usage[f"in_{kind(d)}"] += (d.token_count or 0) - hit
            self.usage[f"cached_{kind(d)}"] += hit
        for d in usage.response_tokens_details or []:
            self.usage[f"out_{kind(d)}"] += d.token_count or 0
        self.usage["out_TEXT"] += usage.thoughts_token_count or 0

    def cost(self):
        if self.model != DEFAULTS["model"]:
            return None  # PRICE only covers the default model
        return round(sum(tokens * PRICE[key] for key, tokens in self.usage.items()) / 1e6, 4)

    # ----- Gemini session -----

    async def receive(self, session):
        while True:
            got = False
            async for msg in session.receive():
                got = True
                if msg.session_resumption_update and msg.session_resumption_update.resumable \
                        and msg.session_resumption_update.new_handle:
                    self.handle = msg.session_resumption_update.new_handle
                if msg.go_away:
                    log(f"go_away, time left {msg.go_away.time_left}")
                    return
                if msg.usage_metadata:
                    self.count(msg.usage_metadata)
                if msg.tool_call:
                    for fc in msg.tool_call.function_calls or []:
                        self.on_tool(fc)
                sc = msg.server_content
                if not sc:
                    continue
                if sc.interrupted:
                    self.interrupted()
                    if self.ending:  # the user has more to say: stay on the line
                        fc, self.ending = self.ending, None
                        # Not awaited: after a dropped connection only this loop's end brings the next one.
                        self.timers.append(asyncio.create_task(self.respond(
                            fc, {"status": f"not hung up, {self.name} kept talking",
                                 "hint": "Listen and answer. Call hang_up again after the next goodbye."},
                            types.FunctionResponseScheduling.SILENT)))
                if sc.model_turn:
                    for part in sc.model_turn.parts or []:
                        if part.inline_data and part.inline_data.data:
                            self.play(part.inline_data.data)
                if sc.input_transcription and sc.input_transcription.text:
                    self.heard(self.name, sc.input_transcription.text)
                if sc.output_transcription and sc.output_transcription.text:
                    self.heard(self.assistant, sc.output_transcription.text)
                if sc.generation_complete or sc.turn_complete:
                    self.end_of_speech()
                if sc.turn_complete and self.ending:
                    event("hangup")
            if not got:
                return  # connection closed

    async def gemini(self):
        """Keeps one Live connection open, resuming after go_away or a drop."""
        first, resumes = True, 0
        while not self.over.is_set():
            try:
                async with self.client.aio.live.connect(model=self.model, config=self.live_config()) as session:
                    self.session = session
                    self.connected.set()
                    if first:
                        event("ready")
                        first = False
                    receiver = asyncio.create_task(self.receive(session))
                    over = asyncio.create_task(self.over.wait())
                    done, _ = await asyncio.wait({receiver, over}, return_when=asyncio.FIRST_COMPLETED)
                    over.cancel()
                    # Out of use before it closes: everything sent from here on waits for the next one.
                    self.connected.clear()
                    self.session = None
                    if receiver in done:
                        if receiver.exception():
                            raise receiver.exception()
                    else:  # the call is over; closing the socket ends the receiver
                        receiver.cancel()
                        await asyncio.gather(receiver, return_exceptions=True)
            except Exception as exc:
                if first or self.handle is None:
                    raise
                log(f"Gemini connection interrupted, resuming: {type(exc).__name__}: {exc}")
            finally:
                self.connected.clear()
                self.session = None
            if not self.over.is_set():
                resumes += 1
                if resumes > 5:
                    raise RuntimeError("the Gemini connection keeps dropping")
                await asyncio.sleep(0.2)

    async def live(self):
        """The open session, waiting through a reconnect; None once the call is over."""
        if not self.connected.is_set() and not self.over.is_set():
            waits = {asyncio.create_task(self.connected.wait()), asyncio.create_task(self.over.wait())}
            _, pending = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
        return None if self.over.is_set() else self.session

    async def deliver(self, send):
        """Runs send(session), again on the next connection if this one breaks meanwhile."""
        while session := await self.live():
            try:
                return await send(session)
            except ConnectionClosed:
                while self.session is session and not self.over.is_set():
                    await asyncio.sleep(0.05)

    async def say(self, text):
        """A bracketed hint as user turn (gemini-live-1 accepts only role "user" in client content)."""
        await self.deliver(lambda session: session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=text)]), turn_complete=True))

    # ----- tools -----

    def on_tool(self, fc):
        name = (fc.name or "").rpartition(":")[2]  # Gemini sometimes says default_api:hang_up
        if name == "hang_up":
            # Gemini often calls this in the middle of its goodbye; turn_complete then ends the call.
            self.ending = fc
            self.timers.append(asyncio.create_task(self.hang_up_when_quiet(fc)))
            return
        if name not in ("look_up", "do_action"):
            log(f"unknown tool {fc.name}")
            return
        task = asyncio.create_task(self.ask(fc, name))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def hang_up_when_quiet(self, fc):
        """Fallback in case no turn_complete follows hang_up."""
        started = time.monotonic()
        while self.ending is fc:
            if time.monotonic() - max(started, self.last_audio) > HANG_UP_QUIET:
                event("hangup")
                return
            await asyncio.sleep(0.5)

    async def respond(self, fc, response, scheduling=types.FunctionResponseScheduling.WHEN_IDLE):
        await self.deliver(lambda session: session.send_tool_response(function_responses=[types.FunctionResponse(
            id=fc.id, name=fc.name, response=response, scheduling=scheduling)]))

    def agent_prompt(self, action, request):
        if action:
            rule = (f"{self.name} has just explicitly agreed on the phone to this action: {request}\n"
                    "Carry it out: check for conflicts and the current state first, and read the result back "
                    "afterwards. Do not carry out deletions, appointments with other people, spending or messages to "
                    f"third parties; those need confirmation in writing.\n"
                    f"Start your answer with exactly one of these: {', '.join(STATUS)}.")
            if self.args.dry_run:
                rule += ' TEST RUN: carry out and change nothing. Only check, and answer with "NOT DONE: test run, would …".'
        else:
            rule = f"Question: {request}\nThis is a question. Change nothing."
        return (f"[Phone call, {dt.datetime.now():%Y-%m-%d %H:%M}] You are {self.assistant} and you are on the phone with "
                f"{self.name} right now. Your phone voice has no tools of its own and relies on you.\n{rule}\n"
                f"Answer as {self.assistant} in the first person, in the language {self.config['language']}, in at most "
                "three short sentences that are easy to say out loud, without Markdown, lists or links.\n\n"
                f"Background your phone voice was given:\n{persona() or 'none'}\n\n"
                f"Already looked up or done in this call:\n{self.actions_text()}\n\n"
                f"The call so far (automatic transcript, may contain errors):\n{self.transcript_text()}")

    async def ask_agent(self, action, request):
        """One run of agent_command. One at a time, so later requests see the earlier results."""
        async with self.agent_lock:
            return await run_command(self.config["agent_command"], self.agent_prompt(action, request), ASK_TIMEOUT)

    async def ask(self, fc, name):
        action = name == "do_action"
        a = fc.args or {}
        entry = {"tool": name, "request": str(a.get("task" if action else "question") or ""), "result": None}
        self.actions.append(entry)
        work = asyncio.create_task(self.ask_agent(action, entry["request"]))
        done, _ = await asyncio.wait({work}, timeout=ASK_PATIENCE)
        if not done:
            await self.respond(fc, {"status": "still running, no result yet",
                                    "hint": f"Do not claim that it is done. Only tell {self.name} that the result will "
                                            "follow in a moment."})
        try:
            entry["result"] = await work
        except Exception as exc:
            entry["result"] = f"NOT DONE: error: {exc}" if action else f"Error: {exc}"
        result = {"result": entry["result"]}
        if action:
            entry["status"], result["result"] = outcome(entry["result"])
            result = {"status": entry["status"], **result}
        # A late result would interrupt the goodbye: hold it back until the call is over or the user keeps talking.
        while not done and self.ending and not self.over.is_set():
            await asyncio.sleep(0.1)
        if self.over.is_set():
            return
        if done:
            await self.respond(fc, result)
        else:
            status = f", status: {result['status']}" if action else ""
            await self.say(f'[Result for "{entry["request"]}"{status}: {result["result"]}]')

    # ----- service events -----

    async def from_service(self):
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
        try:
            while True:
                kind, size = struct.unpack(">cI", await reader.readexactly(5))
                payload = await reader.readexactly(size)
                if kind == b"A":
                    session = self.session
                    if session is not None and self.answered_at is not None:
                        try:
                            for i in range(0, len(payload), CHUNK_BYTES):
                                await session.send_realtime_input(
                                    audio=types.Blob(data=payload[i:i + CHUNK_BYTES], mime_type="audio/pcm;rate=16000"))
                        except ConnectionClosed:
                            pass  # gemini() reconnects; this moment of audio is lost
                    continue
                msg = json.loads(payload)
                if msg["event"] == "answered":
                    self.answered_at = dt.datetime.now().astimezone()
                    self.user_spoke = time.monotonic()
                    self.timers = [asyncio.create_task(self.say("[The call was answered.]")),
                                   asyncio.create_task(self.time_limit()), asyncio.create_task(self.silence())]
                elif msg["event"] == "ended":
                    self.end_reason = msg.get("reason", "")
                    return
        except asyncio.IncompleteReadError:
            self.end_reason = self.end_reason or "service closed"

    async def time_limit(self):
        await asyncio.sleep(WRAP_UP_AT)
        await self.say(f"[The call has been running for {WRAP_UP_AT // 60} minutes. Wrap up, say goodbye and call hang_up.]")
        await asyncio.sleep(HANG_UP_AT - WRAP_UP_AT)
        event("hangup")

    async def silence(self):
        """Ends a call nobody talks in anymore, e.g. a forgotten line. A running lookup counts as conversation."""
        warned = False
        while True:
            await asyncio.sleep(5)
            if self.tasks:
                self.user_spoke = time.monotonic()
            quiet = time.monotonic() - self.user_spoke
            if quiet < SILENCE_AT:
                warned = False
            elif not warned:
                warned = True
                log("silence, asking")
                await self.say(f"[Nothing has been heard from {self.name} for {SILENCE_AT // 60} minutes. "
                               "Ask briefly whether they are still there.]")
            elif quiet >= SILENCE_AT + SILENCE_GRACE:
                log("silence, hanging up")
                event("hangup")
                return

    async def run(self):
        service = asyncio.create_task(self.from_service())
        gemini = asyncio.create_task(self.gemini())
        done, _ = await asyncio.wait({service, gemini}, return_when=asyncio.FIRST_COMPLETED)
        self.over.set()
        for timer in self.timers:
            timer.cancel()
        if gemini in done and gemini.exception():
            exc = gemini.exception()
            if self.answered_at is None and not self.end_reason:
                raise exc
            log(f"Gemini ended: {type(exc).__name__}: {exc}")
            event("hangup")  # the call cannot go on without Gemini
            self.end_reason = self.end_reason or f"gemini: {type(exc).__name__}"
            await service
        # Let the Live loop leave its connection cleanly; cancelling it mid-call would close with 1011.
        await asyncio.wait({gemini}, timeout=5)
        gemini.cancel()
        if self.tasks:  # running lookups and actions belong in the note
            await asyncio.wait(set(self.tasks), timeout=300)
        await self.finish()

    # ----- after the call -----

    async def summary(self):
        """The agent's note on the call; empty without an agent."""
        if not self.config["agent_command"]:
            return ""
        prompt = (
            f"You are {self.assistant}. Your phone call with {self.name} is over. Write your note about it. Use no tools "
            f"and carry out nothing. At most five short lines in the language {self.config['language']}: outcome, "
            "agreements, open points. Put every deletion, appointment with other people, expense or message to third "
            "parties that still needs confirmation on a line of its own. Output only the note.\n"
            f"Reason for the call: {self.args.reason or f'{self.name} called'}\n"
            f"Background your phone voice was given:\n{persona() or 'none'}\n"
            f"Looked up and done during the call:\n{self.actions_text()}\n"
            f"Transcript (automatic, may contain errors):\n{self.transcript_text()}")
        try:
            return await run_command(self.config["agent_command"], prompt, 120)
        except Exception as exc:
            return f"No summary possible ({exc})."

    async def finish(self):
        ended = dt.datetime.now().astimezone()
        if self.answered_at is None:
            minutes = 0.0
            note = f"Call not established ({self.end_reason or 'unknown'})."
            if self.args.reason:
                note += f" Reason for the call: {self.args.reason}"
        else:
            minutes = round((ended - self.answered_at).total_seconds() / 60, 1)
            note = await self.summary()
        record = {"start": self.started.isoformat(timespec="seconds"), "direction": self.args.direction,
                  "reason": self.args.reason, "end_reason": self.end_reason, "minutes": minutes,
                  "note": note, "actions": self.actions, "transcript": self.transcript,
                  "usage": self.usage, "cost_usd": self.cost()}
        if self.args.dry_run:
            log("record (dry run, not saved):\n" + json.dumps(record, ensure_ascii=False, indent=2))
            return
        with open(STATE / "calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        # The user knows about their own missed call to the assistant, so that is not reported.
        missed_incoming = self.answered_at is None and self.args.direction == "in"
        if note and self.config["notify_command"] and not missed_incoming:
            try:
                await run_command(self.config["notify_command"], f"Phone: {note}", 120)
            except Exception as exc:
                log(f"notify_command failed: {exc}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("in", "out"), required=True)
    parser.add_argument("--reason", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default="")
    args = parser.parse_args()
    try:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        config = load_config()
        context = ""
        if config["context_command"]:
            try:
                context = await run_command(config["context_command"], "", CONTEXT_TIMEOUT[args.direction])
            except Exception as exc:  # a call without fresh context beats no call
                log(f"context_command failed: {exc}")
        instruction = build_instruction(config, args.direction, args.reason, context)
        await Call(args, config, genai.Client(api_key=key, http_options={"api_version": "v1beta"}), instruction).run()
    except Exception as exc:
        log(f"{type(exc).__name__}: {exc}")
        event("failed", error=f"{type(exc).__name__}: {exc}"[:300])
        sys.exit(1)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["--check"]:
        try:
            load_config()
        except (OSError, ValueError) as exc:
            sys.exit(str(exc))
    else:
        asyncio.run(main())
