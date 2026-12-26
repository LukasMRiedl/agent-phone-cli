# WhatsApp voice calls with Gemini Live

[![test](https://github.com/LukasMRiedl/whatsapp-gemini-live/actions/workflows/test.yml/badge.svg)](https://github.com/LukasMRiedl/whatsapp-gemini-live/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Talk to your AI assistant on the phone, over ordinary WhatsApp calls. Your assistant can call you, and you can call it. The conversation runs on Google's [Gemini Live API](https://ai.google.dev/gemini-api/docs/live), so it is speech to speech: you can talk over it, and there is no separate speech recognition or text-to-speech to set up.

Connect any command-line AI agent, such as [Hermes Agent](https://hermes-agent.nousresearch.com/) or Claude Code, and the voice can look things up and carry out actions during the call.

- **Incoming and outgoing calls.** Your agent or a cron job starts a call with one command.
- **Only you.** Calls from any number other than yours are rejected, and so are group calls.
- **Works with any agent** that reads a prompt from stdin and prints an answer. It also works with no agent at all.
- **Slow lookups do not block the conversation.** The voice keeps talking and passes the result on when it arrives, without cutting anyone off.
- **You can talk over it.** The voice gets quieter first. A "mhm" does not stop it, a "stop" or a longer remark does.
- **Actions need a spoken yes**, and the voice only says "done" if the agent reports that it is done.
- **A note after each call**, with transcript and estimated cost, in a local file.
- **Self-hosted, no phone provider.** No Twilio, no SIP and no WhatsApp Business API.

> [!WARNING]
> This uses an unofficial WhatsApp client. It is not affiliated with or endorsed by WhatsApp, Meta or Google. Automating a WhatsApp account can violate the terms of service, and **the account can be banned**. Use a separate number for the assistant, and only call yourself.

## Status

This is the generalized version of a private assistant that has held real calls this way since December 2026. An earlier state of the generalized version was run end to end against Gemini Live with the simulator below and placed a real outgoing WhatsApp call that was answered, with audio in both directions.

The faster replies, the lookups that run alongside the conversation and the handling of interruptions were taken over from the private version on 26 December 2026. There they were tested against Gemini Live with a synthetic voice, in German. In this version they are covered by unit tests only. **Not yet confirmed on a real call:** incoming calls, talking over the voice, lookups and actions. If you try it, please [open an issue](https://github.com/LukasMRiedl/whatsapp-gemini-live/issues) and say how it went.

## How it works

```mermaid
flowchart LR
    you([Your phone]) <-- WhatsApp call --> service[Go service]
    service <-- 16 kHz audio --> bridge[Python bridge]
    bridge <-- speech to speech --> gemini[Gemini Live]
    bridge -- look_up / do_action --> agent[Your agent]
    trigger[Agent, cron, script] -- "call --reason" --> service
```

The Go service holds the WhatsApp connection with [meowcaller](https://github.com/purpshell/meowcaller). For each call it starts `bridge.py`, which connects the audio with a Gemini Live session. An outgoing call is only dialed, and an incoming one only answered, once Gemini is ready.

**Lookups.** Gemini calls `look_up` and `do_action` as non-blocking functions, and the result goes back with the scheduling `WHEN_IDLE`, so it interrupts nobody. If both sides are silent for 8 seconds meanwhile, the bridge asks the voice to pick up the conversation.

**Silence.** While you are silent, WhatsApp sends only a packet now and then. Gemini measures the end of your turn in the audio it receives, so the bridge fills the missing time with silence. With such gaps simulated, the private version replied after 1.2 to 1.4 seconds instead of 8.0 to 8.5.

**Talking over the voice.** While the voice is speaking, the bridge holds your audio back and lowers the volume to 30 %. After a short interjection a small Gemini model writes down what you said. On a stop word the voice stops, otherwise it returns to full volume. If you talk for more than about 1.2 seconds, the voice stops and Gemini hears everything from your first sound. The bridge cannot tell voices apart, so another person in the room can stop it too.

## Requirements

- Linux with an always-on connection. macOS may work but is untested. Windows needs WSL.
- [Go](https://go.dev/dl/) 1.26 or newer and Python 3.11 or newer
- A [Gemini API key](https://aistudio.google.com/apikey)
- A **second WhatsApp account** for the assistant, on its own phone number. You call that account, and it calls you.

## Setup

```sh
git clone https://github.com/LukasMRiedl/whatsapp-gemini-live.git ~/whatsapp-gemini-live
cd ~/whatsapp-gemini-live
go build -o whatsapp-gemini-live .
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

mkdir -m 700 ~/.whatsapp-gemini-live
cp config.example.json ~/.whatsapp-gemini-live/config.json   # then enter your own number and name
```

Put the API key into `~/.whatsapp-gemini-live/.env`:

```
GEMINI_API_KEY=your-key
```

### Try it without WhatsApp

```sh
set -a; . ~/.whatsapp-gemini-live/.env; set +a
.venv/bin/python simulate.py                 # just the greeting
.venv/bin/python simulate.py question.wav    # plays your recording as the caller
```

The assistant's voice is written to `answers.wav`. Like a phone, the simulator sends little audio during silence; `--no-gaps` sends all of it. Each run uses the Gemini API and costs a few cents.

### Link WhatsApp and start

```sh
./whatsapp-gemini-live pair     # scan the QR code with the phone of the assistant's account
./whatsapp-gemini-live serve
```

In a second terminal:

```sh
./whatsapp-gemini-live status
./whatsapp-gemini-live call --reason "Remind me to leave for training at 5:30"
```

To keep it running, install the systemd user service:

```sh
mkdir -p ~/.config/systemd/user
cp systemd/whatsapp-gemini-live.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now whatsapp-gemini-live
loginctl enable-linger          # keep it running after you log out
journalctl --user -u whatsapp-gemini-live -f
```

## Configuration

`~/.whatsapp-gemini-live/config.json`:

| Key | Default | Meaning |
|---|---|---|
| `phone` | required | Your number in international format. The only number that is called and answered. |
| `name` | `the user` | Your name |
| `assistant_name` | `Assistant` | What the assistant calls itself |
| `language` | `en-US` | Language code of the conversation, for example `de-DE`, `es-ES` or `pt-BR` |
| `voice` | Gemini's default | Name of a Gemini Live voice |
| `model` | `gemini-live-1` | Gemini Live model |
| `vocabulary` | `[]` | Names and terms that speech recognition should know |
| `stop_words` | English words such as `stop`, `wait`, `no` | Short interjections that stop the voice. Set your own if `language` is not English, for example `["stopp", "warte", "halt", "nein"]`. The assistant's name always counts. |
| `agent_command` | none | Answers questions and carries out actions, see below |
| `context_command` | none | Its output is given to the voice at the start of every call |
| `notify_command` | none | Receives the note after a call, missed outgoing calls and connection problems on stdin |

An optional `persona.md` in the same directory describes the assistant's personality and what it should know about you. Set `WHATSAPP_GEMINI_LIVE_HOME` to use another directory.

The commands run in `sh`. Restart the service after changing `phone` or `notify_command`; everything else applies from the next call.

`context_command` must finish within 5 seconds for incoming calls, because the phone is already ringing, and within 40 seconds for outgoing calls. If it takes longer, the call goes ahead without it. Cache slow sources such as calendars in a file. What the voice already knows it answers at once, so data you often ask about belongs here.

The timing is set by constants at the top of `bridge.py`:

| Constant | Default | Meaning |
|---|---|---|
| `PAUSE_MS` | 800 | Silence in milliseconds that ends your turn. Raise it if the voice cuts you off while you are thinking. |
| `DUCK` | `True` | `False` lets Gemini stop the voice at your first sound |
| `DUCK_GAIN` | 0.3 | Volume while you talk over the voice |
| `BARGE_IN` | 1.2 | Seconds of talking that stop the voice |
| `LOOKUP_QUIET` | 8 | Seconds of silence during a lookup before the voice picks up the conversation |

## Connect your AI agent

`agent_command` gets a prompt on stdin and prints the answer to stdout. The prompt contains the question or the confirmed action, the transcript so far and earlier results. Without an agent, the voice can only talk about what is in `persona.md` and the output of `context_command`, and no note is written.

**Hermes Agent** ([full example](examples/hermes/config.json)):

```json
"agent_command": "hermes chat -Q --oneshot --source tool --query-file -",
"context_command": "cat ~/.hermes/SOUL.md ~/.hermes/memories/USER.md ~/.hermes/memories/MEMORY.md 2>/dev/null || true",
"notify_command": "hermes send -t telegram -q -f -"
```

**Claude Code** ([full example](examples/claude-code/config.json)), here limited to reading files and searching the web:

```json
"agent_command": "cd ~/assistant && claude -p --tools Read,Glob,Grep,WebSearch --allowedTools Read,Glob,Grep,WebSearch --strict-mcp-config"
```

### Let the agent call you

Add something like this to your agent's instructions:

> If something is urgent and I have not reacted to messages, call me: `~/whatsapp-gemini-live/whatsapp-gemini-live call --reason "<why you are calling and what you need from me>"`. The command returns at once. The outcome is in the last line of `~/.whatsapp-gemini-live/calls.jsonl` after the call.

## Security and privacy

- `agent_command` runs with the rights of your user account, driven by what is said on the phone. Give the agent only the permissions you would hand to someone holding your phone.
- The prompts tell the agent not to delete anything, spend money, or write to other people from a call. That is an instruction to a model, not a technical barrier.
- The audio and the assistant's context go to Google. Check the [Gemini API terms](https://ai.google.dev/gemini-api/terms) for how the data is used, which differs between the free and the paid tier.
- Audio is not stored. Transcripts and notes are kept in `calls.jsonl`, readable only by your user. Delete the file whenever you like.
- `whatsapp.db` contains the login of the assistant's WhatsApp account. Treat it like a password.

## FAQ

**How much does a call cost?**
Short calls came to about 3 to 4 US cents per minute with `gemini-live-1` in December 2026. The lookups of your agent are extra. Each record in `calls.jsonl` has an estimate. It leaves out the small model that writes down short interjections.

**The voice replies slowly. What can I check?**
`reply_seconds` in `calls.jsonl` lists the seconds from your last word to the first sound of each reply, and `seconds` under `actions` how long each lookup took. If only lookups are slow, the time is spent in your agent.

**Can I use my own WhatsApp account for the assistant?**
No. WhatsApp cannot call itself, so the assistant needs its own account and number.

**Does it work with the WhatsApp Business API or Twilio?**
It needs neither. It links to a normal WhatsApp account as a linked device, like WhatsApp Web.

**Can it call other people?**
No. It only calls and answers the number in `config.json`, on purpose.

**How long can a call last?**
After 14 minutes the assistant wraps up, and at 15:30 it hangs up. It also ends a call after about three minutes of silence. The limits are constants at the top of `bridge.py`.

**Can I use local models instead of Gemini?**
Not with this project. [AgentCaller](https://github.com/rotsch-repos/AgentCaller) is also based on meowcaller and connects your own speech recognition, language model and speech synthesis.

**WhatsApp reports an outdated client. What now?**
Update the two libraries and rebuild: `go get github.com/purpshell/meowcaller@latest github.com/polymorfa/hypermeow@latest && go mod tidy && go build -o whatsapp-gemini-live .`

## Development

```sh
go vet ./... && go test ./...
.venv/bin/python -m unittest
```

Bug reports and pull requests are welcome. Never include real phone numbers, transcripts or your `whatsapp.db`.

## Credits

[meowcaller](https://github.com/purpshell/meowcaller) by Rajeh Taher does the hard part: WhatsApp call signalling and the audio codec in pure Go. The WhatsApp connection comes from [hypermeow](https://github.com/polymorfa/hypermeow), a fork of [whatsmeow](https://github.com/tulir/whatsmeow).

## License

[MIT](LICENSE). The dependencies have their own licenses, for example MPL-2.0 for hypermeow.
