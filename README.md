# agent-phone-cli

[![test](https://github.com/LukasMRiedl/agent-phone-cli/actions/workflows/test.yml/badge.svg)](https://github.com/LukasMRiedl/agent-phone-cli/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A phone for your AI agent. It calls you when something matters, and you can call it whenever you like.

```sh
agent-phone-cli call --reason "The 5:30 train is cancelled. The next one leaves at 6:10."
```

Your phone rings with an ordinary WhatsApp call. You talk to your agent, it looks things up while you speak, and it carries out what you confirm.

Works with [Hermes Agent](https://hermes-agent.nousresearch.com/), Claude Code and any other agent that runs on the command line.

- **Natural conversation.** Interrupt it at any time. The voice runs on Google's [Gemini Live API](https://ai.google.dev/gemini-api/docs/live).
- **No waiting on the line.** The voice keeps talking while your agent works in the background.
- **Only you.** Calls from other numbers and group calls are rejected.
- **You stay in control.** Actions need your spoken yes.
- **A record of every call**, with transcript, estimated cost and a short note from your agent.
- **Self-hosted.** No Twilio, no SIP, no WhatsApp Business API.

> [!WARNING]
> This uses an unofficial WhatsApp client and is not affiliated with WhatsApp, Meta or Google. Automating a WhatsApp account can violate the terms of service. Use a separate number for the assistant, and only call yourself.

## How it works

```mermaid
flowchart LR
    you([Your phone]) <-- WhatsApp call --> service[Go service]
    service <-- 16 kHz audio --> bridge[Python bridge]
    bridge <-- speech to speech --> gemini[Gemini Live]
    bridge -- look_up / do_action --> agent[Your agent]
    trigger[Agent, cron, script] -- "call --reason" --> service
```

The Go service stays connected to WhatsApp and handles the calls. For each call it starts `bridge.py`, which connects the audio with Gemini Live. It dials or answers only once Gemini is ready.

If you talk while the voice is speaking, it gets quieter. A "mhm" does not stop it, a "stop" or a longer remark does. It cannot tell voices apart, so other people in the room can interrupt it too.

## Requirements

- Linux with an always-on connection. macOS may work but is untested. Windows needs WSL.
- [Go](https://go.dev/dl/) 1.26 or newer and Python 3.11 or newer
- A [Gemini API key](https://aistudio.google.com/apikey)
- A **second WhatsApp account** for the assistant, on its own phone number. WhatsApp cannot call itself, so your own account does not work.

## Setup

```sh
git clone https://github.com/LukasMRiedl/agent-phone-cli.git ~/agent-phone-cli
cd ~/agent-phone-cli
go build -o agent-phone-cli .
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

mkdir -m 700 ~/.agent-phone-cli
cp config.example.json ~/.agent-phone-cli/config.json   # then enter your number, name and language
```

Put the API key into `~/.agent-phone-cli/.env`:

```
GEMINI_API_KEY=your-key
```

### Try it without WhatsApp

```sh
set -a; . ~/.agent-phone-cli/.env; set +a
.venv/bin/python simulate.py                 # just the greeting
.venv/bin/python simulate.py question.wav    # plays your 16-bit WAV recording as the caller
```

The assistant's voice is written to `answers.wav`. Like a phone, the simulator sends little audio during silence; `--no-gaps` sends all of it. Each run uses the Gemini API and costs a few cents.

### Link WhatsApp and start

```sh
./agent-phone-cli pair     # scan the QR code with the phone of the assistant's account
set -a; . ~/.agent-phone-cli/.env; set +a
./agent-phone-cli serve
```

In a second terminal, in the same directory:

```sh
./agent-phone-cli status
./agent-phone-cli call --reason "Remind me to leave for training at 5:30"
```

To keep it running, stop `serve` with Ctrl+C and install the systemd user service:

```sh
mkdir -p ~/.config/systemd/user
cp systemd/agent-phone-cli.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now agent-phone-cli
loginctl enable-linger          # keep it running after you log out
journalctl --user -u agent-phone-cli -f
```

## Configuration

`~/.agent-phone-cli/config.json`:

| Key | Default | Meaning |
|---|---|---|
| `phone` | required | Your number in international format. The only number that is called and answered. |
| `name` | `the user` | Your name |
| `assistant_name` | `Assistant` | What the assistant calls itself |
| `language` | `en-US` | Language code of the conversation, for example `de-DE`, `es-ES` or `pt-BR` |
| `voice` | Gemini's default | Name of a Gemini Live voice |
| `model` | `gemini-live-1` | Gemini Live model |
| `vocabulary` | `[]` | Names and terms that speech recognition should know |
| `stop_words` | English words such as `stop`, `wait`, `no` | Short interjections that stop the voice. Set your own if `language` is not English. The assistant's name always counts. |
| `agent_command` | none | Answers questions and carries out actions, see below |
| `context_command` | none | Its output is given to the voice at the start of every call |
| `notify_command` | none | Receives the note after a call, missed outgoing calls and connection problems on stdin |

An optional `persona.md` in the same directory describes the assistant's personality and what it should know about you. To use another directory, set `AGENT_PHONE_CLI_HOME` for every command, and set it and the path to `.env` in the systemd service.

The commands run in `sh`. Restart the service after changing `phone`, `notify_command` or `.env`; everything else applies from the next call.

`context_command` must finish within 5 seconds for incoming calls, because the phone is already ringing, and within 40 seconds for outgoing calls. Otherwise the call goes ahead without it. The voice answers at once from this output, so put data here that you often ask about, and cache slow sources such as calendars in a file.

The timing is set by constants at the top of `bridge.py`:

| Constant | Default | Meaning |
|---|---|---|
| `PAUSE_MS` | 800 | Silence in milliseconds that ends your turn. Raise it if the voice cuts you off while you are thinking. |
| `DUCK` | `True` | `False` lets Gemini stop the voice at your first sound |
| `DUCK_GAIN` | 0.3 | Volume while you talk over the voice |
| `BARGE_IN` | 1.2 | Seconds of talking that stop the voice |
| `LOOKUP_QUIET` | 8 | Seconds of silence during a lookup before the voice picks up the conversation |

## Connect your AI agent

`agent_command` gets a prompt on stdin and prints the answer to stdout. The prompt contains the question or the confirmed action, `persona.md`, the transcript so far and earlier results. After the call, the same command writes the note. An answer may take up to 4 minutes, the note up to 2.

Without an agent, the voice cannot look anything up or carry anything out. Besides your name, it knows about you only what is in `persona.md` and the output of `context_command`, and a finished call gets no note.

**Hermes Agent** ([full example](examples/hermes/config.json)), with notes sent to Telegram:

```json
"agent_command": "hermes chat -Q --oneshot --source tool --query-file -",
"context_command": "cat ~/.hermes/SOUL.md ~/.hermes/memories/USER.md ~/.hermes/memories/MEMORY.md 2>/dev/null || true",
"notify_command": "hermes send -t telegram -q -f -"
```

**Claude Code** ([full example](examples/claude-code/config.json)), limited to reading files and searching the web:

```json
"agent_command": "cd ~/assistant && claude -p --tools Read,Glob,Grep,WebSearch --allowedTools Read,Glob,Grep,WebSearch --strict-mcp-config"
```

### Let the agent call you

Add something like this to your agent's instructions:

> If something is urgent and I have not reacted to messages, call me: `~/agent-phone-cli/agent-phone-cli call --reason "<why you are calling and what you need from me>"`. The command returns at once. Afterwards, `last_call` in the output of `~/agent-phone-cli/agent-phone-cli status` says how the call ended. If it was dialed, the note follows shortly after in the last line of `~/.agent-phone-cli/calls.jsonl`.

## Security and privacy

- `agent_command` runs with the rights of your user account, driven by what is said on the phone. Give the agent only the permissions you would hand to someone holding your phone.
- The voice is told to ask for your yes before every action, and the agent not to delete anything, spend money or write to other people during a call. These are instructions to AI models; nothing enforces them.
- The audio and the assistant's context go to Google. Check the [Gemini API terms](https://ai.google.dev/gemini-api/terms) for how the data is used, which differs between the free and the paid tier.
- Audio is not stored. Transcripts and notes are kept in `calls.jsonl`, readable only by your user. Delete the file whenever you like. Your agent also gets the transcript and may store it.
- `whatsapp.db` contains the login of the assistant's WhatsApp account. Treat it like a password.

## FAQ

**How much does a call cost?**
Short calls came to about 3 to 4 US cents per minute with `gemini-live-1` (December 2026), plus whatever your agent costs. With this model, `calls.jsonl` has an estimate for each call.

**The voice replies slowly. What can I check?**
`reply_seconds` in `calls.jsonl` lists the seconds from your last word to the first sound of each reply, and `seconds` under `actions` how long each lookup took. If only lookups are slow, the time is spent in your agent.

**How long can a call last?**
After 14 minutes the assistant wraps up, and at 15:30 it hangs up. If you say nothing for 3 minutes, it asks whether you are still there, and hangs up about 30 seconds later. The limits are constants at the top of `bridge.py`.

**Can I use local models instead of Gemini?**
No, but [AgentCaller](https://github.com/rotsch-repos/AgentCaller) can.

**WhatsApp reports an outdated client. What now?**
Update the two libraries and rebuild: `go get github.com/purpshell/meowcaller@latest github.com/polymorfa/hypermeow@latest && go mod tidy && go build -o agent-phone-cli .`. Then restart the service.

## Development

```sh
go vet ./... && go test ./...
.venv/bin/python -m unittest
```

[Bug reports](https://github.com/LukasMRiedl/agent-phone-cli/issues) and pull requests are welcome. Never include real phone numbers, transcripts or your `whatsapp.db`.

## Credits

[meowcaller](https://github.com/purpshell/meowcaller) by Rajeh Taher does the hard part: WhatsApp call signalling and the audio codec in pure Go. The WhatsApp connection comes from [hypermeow](https://github.com/polymorfa/hypermeow), a fork of [whatsmeow](https://github.com/tulir/whatsmeow).

## License

[MIT](LICENSE). The dependencies have their own licenses, for example MPL-2.0 for hypermeow.
