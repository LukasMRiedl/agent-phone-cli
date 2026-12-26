"""Unit tests without network: .venv/bin/python -m unittest"""
import argparse
import asyncio
import io
import json
import os
import socket
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import bridge
from google.genai import types
from websockets.exceptions import ConnectionClosedOK


def make_call(**config):
    config = {**bridge.DEFAULTS, "name": "Alex", "assistant_name": "Nova", **config}
    args = argparse.Namespace(direction="out", reason="test", dry_run=False, model="")
    return bridge.Call(args, config, None, "instruction")


class Frames:
    """Captures what the bridge sends to the service."""
    def __enter__(self):
        self.raw = io.BytesIO()
        self.stdout = io.TextIOWrapper(self.raw)
        self.patch = mock.patch.object(bridge.sys, "stdout", self.stdout)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()

    def read(self):
        data, frames = self.raw.getvalue(), []
        while data:
            kind, size = struct.unpack(">cI", data[:5])
            frames.append((kind, data[5:5 + size]))
            data = data[5 + size:]
        return frames

    def events(self):
        return [json.loads(data)["event"] for kind, data in self.read() if kind == b"E"]


class BridgeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        patch = mock.patch.object(bridge, "STATE", self.state)
        patch.start()
        self.addCleanup(patch.stop)

    def test_outcome(self):
        self.assertEqual(bridge.outcome("DONE: reminder set"), ("done", "reminder set"))
        self.assertEqual(bridge.outcome("**NOT DONE** – conflict"), ("not done", "conflict"))
        self.assertEqual(bridge.outcome("NEEDS CONFIRMATION. Deletion"), ("needs confirmation", "Deletion"))
        self.assertEqual(bridge.outcome("I set it"), ("unclear", "I set it"))

    def test_tools_need_an_agent(self):
        def names(command):
            return [d.name for d in bridge.tools({**bridge.DEFAULTS, "agent_command": command})[0].function_declarations]
        self.assertEqual(names(""), ["hang_up"])
        self.assertEqual(names("cat"), ["hang_up", "look_up", "do_action"])

    def test_instruction(self):
        (self.state / "persona.md").write_text("Likes {braces}.", encoding="utf-8")
        (self.state / "calls.jsonl").write_text(
            json.dumps({"start": "2026-01-01T10:00:00+00:00", "note": "Agreed on Friday."}) + "\n", encoding="utf-8")
        config = {**bridge.DEFAULTS, "name": "Alex", "language": "fr-FR"}
        text = bridge.build_instruction(config, "out", "Dentist at 3", "calendar: {free}")
        for part in ("Dentist at 3", "fr-FR", "Likes {braces}.", "calendar: {free}", "Agreed on Friday."):
            self.assertIn(part, text)
        self.assertNotIn("look_up", text)
        self.assertIn("look_up", bridge.build_instruction({**config, "agent_command": "cat"}, "in", "", ""))

    def test_audio_leaves_in_whole_frames(self):
        call = make_call()
        with Frames() as frames:
            call.play((np.ones(24000, dtype="<i2") * 1000).tobytes())
            call.end_of_speech()
        sent = frames.read()
        self.assertTrue(all(kind == b"A" and len(data) % bridge.FRAME_BYTES == 0 for kind, data in sent))
        self.assertAlmostEqual(sum(len(d) for _, d in sent) / 32000, 1.0, delta=0.07)

    def test_run_command(self):
        self.assertEqual(asyncio.run(bridge.run_command("cat", "héllo $(id)\n", 5)), "héllo $(id)")
        with self.assertRaisesRegex(RuntimeError, "exit code 3: oops"):
            asyncio.run(bridge.run_command("echo oops >&2; exit 3", "", 5))
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "no answer"):
            asyncio.run(bridge.run_command("sleep 30 | cat", "", 0.3))
        self.assertLess(time.monotonic() - start, 5)

    def ask(self, command, name, args):
        call = make_call(agent_command=command)
        call.respond = mock.AsyncMock()

        async def scenario():
            call.on_tool(types.FunctionCall(id="1", name=name, args=args))
            await asyncio.gather(*call.tasks)
        asyncio.run(scenario())
        return call

    def test_action_reports_status(self):
        call = self.ask("echo 'DONE: set for nine'", "do_action", {"task": "remind me"})
        self.assertEqual(call.respond.await_args.args[1], {"status": "done", "result": "set for nine"})
        call = self.ask("exit 1", "do_action", {"task": "remind me"})
        self.assertEqual(call.respond.await_args.args[1]["status"], "not done")

    def lookup(self, silent, loud=0.0):
        """The responses Gemini gets for a lookup of 1.5 s."""
        async def scenario():
            call = make_call()
            call.user_loud = loud
            call.respond = mock.AsyncMock()

            async def ask_agent(action, request):
                for _ in range(15):
                    await asyncio.sleep(0.1)
                    if not silent:
                        call.user_loud = time.monotonic()
                return "42"
            call.ask_agent = ask_agent
            await call.ask(types.FunctionCall(id="1", name="look_up"), "look_up")
            return call
        with mock.patch.object(bridge, "LOOKUP_QUIET", 0.5):
            call = asyncio.run(scenario())
        self.assertAlmostEqual(call.actions[0]["seconds"], 1.5, delta=0.3)
        return call.respond.await_args_list

    def test_silence_during_a_lookup_is_bridged_without_ending_it(self):
        interim, result = self.lookup(silent=True)
        self.assertTrue(interim.kwargs["more"])  # otherwise Gemini starts the same lookup again
        self.assertEqual(result.args[1], {"result": "42"})

    def test_a_lookup_does_not_disturb_a_running_conversation(self):
        self.assertEqual([c.args[1] for c in self.lookup(silent=False)], [{"result": "42"}])

    def test_a_lookup_without_a_word_is_announced(self):
        with mock.patch.object(bridge, "LOOKUP_QUIET", 60):
            first = self.lookup(silent=True, loud=time.monotonic())[0]
        self.assertIn("you are checking", first.args[1]["hint"])
        self.assertTrue(first.kwargs["more"])

    def test_a_repeated_call_runs_only_once(self):
        async def scenario():
            call = make_call()
            call.respond, call.ask_agent = mock.AsyncMock(), mock.AsyncMock(return_value="DONE: set")
            for number in "12":
                call.on_tool(types.FunctionCall(id=number, name="do_action", args={"task": "remind me"}))
            await asyncio.gather(*call.tasks)
            call.on_tool(types.FunctionCall(id="3", name="do_action", args={"task": "remind me"}))  # asked again later
            await asyncio.gather(*call.tasks)
            return call
        call = asyncio.run(scenario())
        self.assertEqual(call.ask_agent.await_count, 2)
        self.assertEqual(call.respond.await_count, 3)

    def test_reply_time_counts_from_the_last_word_to_the_first_sound(self):
        call = make_call()
        with Frames():
            call.user_loud = time.monotonic() - 1
            call.play(bytes(4800))
            call.play(bytes(4800))
        self.assertEqual(call.reply_times, [1.0])

    def test_agent_sees_background_and_earlier_results(self):
        (self.state / "persona.md").write_text("Dentist on Friday.", encoding="utf-8")
        call = make_call(agent_command="cat")
        call.heard("Alex", "Hi")
        call.actions = [{"tool": "look_up", "request": "a", "result": "b"}, {"tool": "look_up", "request": "c", "result": None}]
        prompt = call.agent_prompt(False, "question")
        self.assertIn("Alex: Hi", prompt)
        self.assertIn("a -> b", prompt)
        self.assertIn("Dentist on Friday.", prompt)
        self.assertNotIn("c ->", prompt)

    def hang_up(self, *contents, quiet=60):
        """Events after Gemini calls hang_up and then sends `contents`."""
        async def scenario():
            call = make_call()
            call.respond = mock.AsyncMock()

            async def turn():
                yield types.LiveServerMessage(tool_call=types.LiveServerToolCall(
                    function_calls=[types.FunctionCall(id="1", name="hang_up")]))
                await asyncio.sleep(0.1)
                for content in contents:
                    yield types.LiveServerMessage(server_content=types.LiveServerContent(**content))

            async def nothing():
                return
                yield
            await call.receive(mock.Mock(receive=mock.Mock(side_effect=[turn(), nothing()])))
            await asyncio.sleep(0.6)
            for timer in call.timers:
                timer.cancel()
            return call
        with Frames() as frames, mock.patch.object(bridge, "HANG_UP_QUIET", quiet):
            call = asyncio.run(scenario())
        return call, frames.events()

    def test_hang_up_after_the_goodbye(self):
        self.assertEqual(self.hang_up({"turn_complete": True})[1], ["hangup"])

    def test_hang_up_without_turn_complete(self):
        self.assertEqual(self.hang_up(quiet=0.3)[1], ["hangup"])

    def test_interrupting_the_goodbye_keeps_the_call(self):
        call, events = self.hang_up({"interrupted": True}, {"turn_complete": True}, quiet=0.3)
        self.assertEqual(events, ["flush"])
        self.assertIn("not hung up", call.respond.await_args.args[1]["status"])

    def test_tool_names_may_carry_a_prefix(self):
        """Gemini sometimes calls default_api:hang_up instead of hang_up."""
        async def scenario():
            call = make_call()
            call.on_tool(types.FunctionCall(id="1", name="default_api:hang_up"))
            for timer in call.timers:
                timer.cancel()
            return call.ending
        self.assertIsNotNone(asyncio.run(scenario()))
        call = self.ask("echo 'DONE: set'", "default_api:do_action", {"task": "remind me"})
        self.assertEqual(call.respond.await_args.args[1], {"status": "done", "result": "set"})

    def test_result_does_not_interrupt_the_goodbye(self):
        """Delivering it would count as an interruption and keep the line open."""
        async def scenario(hangs_up):
            call = make_call(agent_command="sleep 0.2; echo 42")
            call.respond = mock.AsyncMock()
            call.ending = types.FunctionCall(id="1", name="hang_up")
            task = asyncio.create_task(call.ask(types.FunctionCall(id="2", name="look_up"), "look_up"))
            await asyncio.sleep(0.4)
            self.assertEqual(call.respond.await_count, 0)
            if hangs_up:
                call.over.set()
            else:
                call.ending = None  # the user kept talking
            await asyncio.wait_for(task, 2)
            return call.respond.await_count
        self.assertEqual(asyncio.run(scenario(True)), 0)
        self.assertEqual(asyncio.run(scenario(False)), 1)

    def test_result_survives_a_reconnect(self):
        async def scenario():
            call = make_call()
            old, new = mock.Mock(), mock.Mock()
            old.send_tool_response = mock.AsyncMock(side_effect=ConnectionClosedOK(None, None))
            new.send_tool_response = mock.AsyncMock()
            call.session = old
            call.connected.set()
            sending = asyncio.create_task(call.respond(types.FunctionCall(id="1", name="look_up"), {"result": "42"}))
            await asyncio.sleep(0.05)
            call.connected.clear()
            call.session = new
            call.connected.set()
            await asyncio.wait_for(sending, 2)
            return new.send_tool_response
        asyncio.run(scenario()).assert_awaited_once()

    def test_caller_audio_during_a_reconnect_does_not_end_the_call(self):
        async def scenario():
            call = make_call()
            call.answered_at = call.started
            call.session = mock.Mock(send_realtime_input=mock.AsyncMock(side_effect=ConnectionClosedOK(None, None)))
            read, write = os.pipe()
            for kind, data in ((b"A", bytes(bridge.FRAME_BYTES)), (b"E", b'{"event": "ended", "reason": "hung up"}')):
                os.write(write, struct.pack(">cI", kind, len(data)) + data)
            with os.fdopen(read, "rb") as stdin, mock.patch.object(bridge.sys, "stdin", stdin):
                await call.from_service()
            os.close(write)
            return call.end_reason
        self.assertEqual(asyncio.run(scenario()), "hung up")

    def test_session_is_out_of_use_before_it_closes(self):
        seen = []

        class Connection:
            async def __aenter__(self):
                return mock.Mock()

            async def __aexit__(self, *exc):
                seen.append((call.session, call.connected.is_set()))
                call.over.set()

        async def scenario():
            call.client = mock.Mock()
            call.client.aio.live.connect.return_value = Connection()
            call.receive = mock.AsyncMock()  # returns at once, as after go_away
            await call.gemini()
        call = make_call()
        with Frames():
            asyncio.run(scenario())
        self.assertEqual(seen, [(None, False)])

    def test_damaged_call_log_is_skipped(self):
        (self.state / "calls.jsonl").write_text('{"start": "2026-01-01T10:00", "note": "ok"}\n{"start": "20', encoding="utf-8")
        self.assertEqual([c["note"] for c in bridge.past_calls()], ["ok"])

    def test_config_is_checked(self):
        def load(**config):
            (self.state / "config.json").write_text(json.dumps({"phone": "+15551234567", **config}), encoding="utf-8")
            return bridge.load_config()
        self.assertEqual(load(language="de-DE")["language"], "de-DE")
        with self.assertRaisesRegex(ValueError, "agent_comand"):
            load(agent_comand="cat")
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            load(vocabulary="Nova")
        with self.assertRaisesRegex(ValueError, "stop_words"):
            load(stop_words=["halt", ""])

    def test_example_configs_are_valid(self):
        root = Path(__file__).parent
        for path in [root / "config.example.json", *root.glob("examples/*/config.json")]:
            (self.state / "config.json").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            bridge.load_config()

    def test_hermes_example_works_with_a_missing_memory_file(self):
        example = json.loads((Path(__file__).parent / "examples/hermes/config.json").read_text(encoding="utf-8"))
        (self.state / ".hermes").mkdir()
        (self.state / ".hermes/SOUL.md").write_text("Kind.", encoding="utf-8")
        with mock.patch.dict(os.environ, {"HOME": str(self.state)}):
            self.assertEqual(asyncio.run(bridge.run_command(example["context_command"], "", 5)), "Kind.")

    def test_finish_saves_and_notifies(self):
        out = self.state / "notified"
        call = make_call(agent_command="echo all good", notify_command=f"cat > '{out}'")
        call.answered_at = call.started
        asyncio.run(call.finish())
        self.assertEqual(out.read_text(), "Phone: all good")
        self.assertEqual(bridge.past_calls()[0]["note"], "all good")

    def test_missed_outgoing_call_is_reported(self):
        out = self.state / "notified"
        call = make_call(notify_command=f"cat > '{out}'")
        call.end_reason = "not answered"
        asyncio.run(call.finish())
        self.assertIn("not answered", out.read_text())

    def test_missing_key_is_reported_to_the_service(self):
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        with Frames() as frames, mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(bridge.sys, "argv", ["bridge.py", "--direction", "in"]), self.assertRaises(SystemExit):
            asyncio.run(bridge.main())
        self.assertEqual(json.loads(frames.read()[0][1])["event"], "failed")


def voice(seconds, level=3000):
    t = np.arange(int(seconds * 16000)) / 16000
    return sum(np.sin(2 * np.pi * 120 * n * t) / n for n in range(1, 20)) * level


def noise(seconds, level):
    return np.random.default_rng(1).normal(0, level, int(seconds * 16000))


def quiet(seconds):
    return noise(seconds, 20)


class TalkOverTest(unittest.TestCase):
    """The user talks while the voice is speaking."""
    def listen(self, *sounds, speaking=lambda t: True):
        ear, sent, events = bridge.Ear(), b"", []
        pcm = np.concatenate(sounds).clip(-32768, 32767).astype("<i2").tobytes()
        for i in range(0, len(pcm) - bridge.CHUNK_BYTES + 1, bridge.CHUNK_BYTES):
            audio, what = ear.feed(pcm[i:i + bridge.CHUNK_BYTES], speaking(i / 32000))
            sent += audio
            if what:
                events.append((what, round(i / 32000, 1)))
            if what == "stop":
                speaking = lambda t: False
        return np.frombuffer(sent, "<i2"), events, ear

    def test_a_short_interjection_is_noticed_quickly_and_kept_from_gemini(self):
        sent, events, _ = self.listen(quiet(1), voice(0.4), quiet(4))
        self.assertEqual([e for e, _ in events], ["start", "short"])
        self.assertLessEqual(events[0][1], 1.2)
        self.assertLessEqual(events[1][1], 2.0)
        self.assertFalse(sent.any())

    def test_going_on_stops_the_voice_and_gemini_hears_it_from_the_start(self):
        sent, events, _ = self.listen(quiet(1), voice(2), quiet(1))
        self.assertEqual([e for e, _ in events], ["start", "stop"])
        self.assertAlmostEqual(events[1][1], 1 + bridge.BARGE_IN, delta=0.2)
        self.assertGreater(np.abs(sent).sum(), 0.98 * np.abs(voice(2)).sum())

    def test_noise_is_not_speech(self):
        engine = np.sin(2 * np.pi * 90 * np.arange(16000 * 8) / 16000) * 4000
        wind = noise(8, 3000) * np.clip(np.sin(np.arange(8 * 16000) / 16000), 0.1, 1)
        knock = np.concatenate([noise(0.05, 9000), quiet(0.5)] * 4)
        for name, sound in {"steady": noise(8, 3000), "engine": engine, "wind": wind, "knocking": knock}.items():
            with self.subTest(name):
                self.assertNotIn("stop", [e for e, _ in self.listen(quiet(1), sound)[1]])
        self.assertEqual(self.listen(noise(8, 3000))[1], [])
        self.assertEqual(self.listen(quiet(1), knock)[1], [])

    def test_speech_is_noticed_above_background_noise(self):
        background = noise(6, 400)
        background[3 * 16000:5 * 16000] += voice(2)  # after 3 s the background is known
        self.assertEqual([e for e, _ in self.listen(background)[1]], ["start", "stop"])

    def test_an_answer_given_just_before_the_voice_ends_reaches_gemini(self):
        sent, _, _ = self.listen(quiet(1), voice(0.4), quiet(3), speaking=lambda t: t < 2.5)
        self.assertGreater((np.abs(sent) > 1000).sum(), 0.4 * 16000 * 0.5)
        sent, _, _ = self.listen(quiet(1), voice(0.4), quiet(6), speaking=lambda t: t < 6)
        self.assertFalse((np.abs(sent) > 1000).any())

    def test_nothing_changes_while_the_voice_is_silent(self):
        sound = np.concatenate([quiet(1), voice(2), quiet(1)])
        sent, _, _ = self.listen(sound, speaking=lambda t: False)
        self.assertTrue((sent == sound.astype("<i2")[:len(sent)]).all())
        self.assertGreaterEqual(len(sent), len(sound) - 480)

    def call(self, said, sound, ending=False):
        """Events for the service, the call and the audio for Gemini when `sound` comes into a long reply."""
        async def scenario():
            call = make_call()
            call.respond = mock.AsyncMock()
            call.write_down = mock.AsyncMock(return_value=said)
            call.play(bytes(48000 * 30))
            if ending:
                call.ending = types.FunctionCall(id="1", name="hang_up")
            pcm, sent = np.concatenate(sound).astype("<i2").tobytes(), b""
            for i in range(0, len(pcm), bridge.CHUNK_BYTES):
                sent += call.overhear(pcm[i:i + bridge.CHUNK_BYTES])
                await asyncio.sleep(0)
            return call, np.frombuffer(sent, "<i2")
        with Frames() as frames:
            call, sent = asyncio.run(scenario())
        return frames.events(), call, sent

    def test_mhm_only_lowers_the_voice(self):
        events, call, sent = self.call("Mhm.", (quiet(1), voice(0.3), quiet(1)))
        self.assertEqual(events, ["gain", "gain"])
        self.assertEqual((call.gain, call.muted, sent.any()), (1.0, False, False))

    def test_a_short_stop_stops(self):
        for said in ("Stop!", "Wait a second.", "No, that's wrong.", "Nova?"):
            events, call, sent = self.call(said, (quiet(1), voice(0.3), quiet(1)))
            self.assertEqual(events, ["gain", "flush"])
            self.assertTrue(call.muted and sent.any())

    def test_stop_words_are_whole_words_and_configurable(self):
        call = make_call()
        self.assertFalse(call.means_stop("I know, nonstop"))
        call = make_call(stop_words=["warte", "¿qué?"], assistant_name="")
        self.assertTrue(call.means_stop("Warte mal"))
        self.assertTrue(call.means_stop("¿Qué?"))
        self.assertFalse(call.means_stop("Stop"))
        self.assertFalse(make_call(stop_words=[], assistant_name="").means_stop("Yes."))

    def test_gemini_gets_the_whole_speech_without_a_gap(self):
        said = voice(2.5)
        _, _, sent = self.call("", (quiet(1), said, quiet(0.3)))
        heard = np.flatnonzero(np.abs(sent) > 1000)
        self.assertAlmostEqual((heard[-1] - heard[0]) / 16000, 2.5, delta=0.05)

    def test_the_rest_of_a_stopped_reply_is_dropped_but_not_the_next(self):
        async def turn():
            yield types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))

        async def nothing():
            return
            yield
        _, call, _ = self.call("", (quiet(1), voice(2)))
        with Frames() as frames:
            call.play(bytes(48000))
            self.assertEqual(frames.raw.getvalue(), b"")
            asyncio.run(call.receive(mock.Mock(receive=mock.Mock(side_effect=[turn(), nothing()]))))
            call.play(bytes(48000))
            self.assertNotEqual(frames.raw.getvalue(), b"")

    def test_talking_into_the_goodbye_keeps_the_call_but_bye_does_not(self):
        _, call, _ = self.call("", (quiet(1), voice(2)), ending=True)
        self.assertIsNone(call.ending)
        self.assertIn("not hung up", call.respond.call_args.args[1]["status"])
        _, call, _ = self.call("Bye.", (quiet(1), voice(0.4), quiet(1)), ending=True)
        self.assertTrue(call.ending)


class GapTest(unittest.TestCase):
    """What Gemini gets when the phone sends packets only now and then."""
    def hear(self, packets, until):
        """Audio for Gemini as [(time, samples)]; packets are {arrival in ms: samples}."""
        async def scenario():
            call, now, sent = make_call(), [100.0], []
            call.arrived = call.heard_until = 100.0
            call.session = mock.Mock()

            async def send(audio):
                sent.append((now[0] - 100, np.frombuffer(audio.data, "<i2")))
            call.session.send_realtime_input = send
            with mock.patch.object(bridge.time, "monotonic", lambda: now[0]):
                for ms in range(0, until, 20):
                    now[0] = 100 + ms / 1000
                    if ms in packets:
                        call.arrived = now[0]
                        await call.hear(packets[ms].astype("<i2").tobytes())
                    elif now[0] - call.arrived > bridge.GAP:
                        await call.hear()
            return sent
        return asyncio.run(scenario())

    def heard(self, sent):
        return np.concatenate([samples for _, samples in sent])

    def test_silence_with_few_packets_lasts_as_long_as_it_took(self):
        word = {ms: voice(0.06) for ms in range(60, 660, 60)}
        for name, rest in (("a packet every 420 ms", range(660, 3000, 420)), ("every 180 ms", range(660, 3000, 180)),
                           ("none", ())):
            with self.subTest(name):
                sent = self.hear(word | {ms: np.zeros(960) for ms in rest}, 3000)
                silent = sum(len(samples) for t, samples in sent if t > 0.6) / 16000
                self.assertAlmostEqual(silent, 2.4, delta=0.35)
                done = next(t for i, (t, _) in enumerate(sent)
                            if t > 0.6 and sum(len(s) for u, s in sent[:i + 1] if u > 0.6) >= 0.8 * 16000)
                self.assertLess(done - 0.6, 0.8 + bridge.GAP + 0.15)

    def test_complete_audio_stays_as_it_is(self):
        packets = {ms: voice(0.06) if ms < 1200 else np.zeros(960) for ms in range(60, 3000, 60)}
        sent = self.heard(self.hear(packets, 3000))
        self.assertTrue((sent == np.concatenate(list(packets.values())).astype("<i2")).all())

    def test_late_packets_arrive_whole_once_and_without_lasting_delay(self):
        speech = np.split(voice(1.2), 20)
        for late in (240, 600):  # below GAP: nothing is added; above: less than PAUSE_MS, so the turn goes on
            with self.subTest(late=late):
                packets = {60 * (i + 1): part for i, part in enumerate(speech[:10])}
                packets[600 + late] = np.concatenate(speech[10:])
                sent = self.hear(packets, 1800)
                heard = self.heard(sent)
                spoken = np.concatenate(speech).astype("<i2")
                self.assertTrue((heard[:9600] == spoken[:9600]).all())
                start = next(i for i, (t, _) in enumerate(sent) if t >= 0.6 + late / 1000)
                self.assertTrue((self.heard(sent[start:])[:9600] == spoken[9600:]).all())
                added = sum(len(s) for t, s in sent[:start] if t > 0.6) / 16000
                self.assertLess(added, 0.01 if late < 1000 * bridge.GAP else bridge.PAUSE_MS / 1000)


class ConnectTest(unittest.TestCase):
    """The connection to Gemini when DNS returns two addresses, as with IPv6 first and IPv4 second. Both are local
    ports here, so the test also runs without IPv6."""
    def connect(self, *hanging):
        """(which address was used, seconds)"""
        async def scenario():
            loop = asyncio.get_running_loop()
            bridge.race_ipv6_and_ipv4(loop)
            servers = [await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0) for _ in range(2)]
            names = [server.sockets[0].getsockname() for server in servers]
            found = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", name) for name in names]
            real = loop.sock_connect

            async def sock_connect(sock, address):
                if names.index(address) in hanging:
                    await asyncio.sleep(60)
                await real(sock, address)
            started = time.monotonic()
            with mock.patch.object(loop, "getaddrinfo", mock.AsyncMock(return_value=found)), \
                    mock.patch.object(loop, "sock_connect", sock_connect):
                transport, _ = await asyncio.wait_for(loop.create_connection(asyncio.Protocol, "google.test", 443), 1)
            used = names.index(transport.get_extra_info("peername"))
            transport.close()
            for server in servers:
                server.close()
            return used, time.monotonic() - started
        return asyncio.run(scenario())

    def test_a_working_first_address_is_used(self):
        self.assertEqual(self.connect()[0], 0)

    def test_a_hanging_first_address_costs_only_a_moment(self):
        used, seconds = self.connect(0)
        self.assertEqual(used, 1)
        self.assertLess(seconds, 0.5)

    def test_without_any_route_the_time_limit_applies(self):
        with self.assertRaises(TimeoutError):
            self.connect(0, 1)


if __name__ == "__main__":
    unittest.main()
