"""Unit tests without network: .venv/bin/python -m unittest"""
import argparse
import asyncio
import io
import json
import os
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

    def ask(self, command, name, args, patience=5):
        call = make_call(agent_command=command)
        call.respond, call.say = mock.AsyncMock(), mock.AsyncMock()
        with mock.patch.object(bridge, "ASK_PATIENCE", patience):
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

    def test_slow_lookup_is_delivered_later(self):
        call = self.ask("sleep 0.5; echo 42", "look_up", {"question": "the answer?"}, patience=0.1)
        self.assertIn("still running", call.respond.await_args.args[1]["status"])
        call.say.assert_awaited_once_with('[Result for "the answer?": 42]')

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
        return call, [json.loads(data)["event"] for _, data in frames.read()]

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
            call.timers[0].cancel()
            return call.ending
        self.assertIsNotNone(asyncio.run(scenario()))
        call = self.ask("echo 'DONE: set'", "default_api:do_action", {"task": "remind me"})
        self.assertEqual(call.respond.await_args.args[1], {"status": "done", "result": "set"})

    def test_late_result_does_not_interrupt_the_goodbye(self):
        """Delivering it would count as an interruption and keep the line open."""
        async def scenario(hangs_up):
            call = make_call(agent_command="sleep 0.2; echo 42")
            call.respond, call.say = mock.AsyncMock(), mock.AsyncMock()
            call.ending = types.FunctionCall(id="1", name="hang_up")
            task = asyncio.create_task(call.ask(types.FunctionCall(id="2", name="look_up"), "look_up"))
            await asyncio.sleep(0.4)
            self.assertEqual(call.say.await_count, 0)
            if hangs_up:
                call.over.set()
            else:
                call.ending = None  # the user kept talking
            await asyncio.wait_for(task, 2)
            return call.say.await_count
        with mock.patch.object(bridge, "ASK_PATIENCE", 0.05):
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


if __name__ == "__main__":
    unittest.main()
