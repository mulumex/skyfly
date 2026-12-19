# OpenSkydive

**An open-source, model-agnostic real-time computer-use agent in the spirit of
OpenAI's Skydive.** Tell it what you want by typing; watch it see your screen,
click, type and annotate while you stay in control.

> Independent project. Not affiliated with or endorsed by OpenAI. It follows
> the *publicly described design* of Skydive (live screen feed, streaming
> actions, user-first interruption, on-screen drawings) and shares no code
> with it. See [RESEARCH.md](RESEARCH.md) for the survey of prior art.

## Highlights

- **Continuous screen feed** — a background thread captures the display and
  keeps only changed frames, each timestamped; the model always reasons about
  the newest screen.
- **Acts while the model is still writing** — the planner replies with one
  command per line, and every line is parsed, safety-checked and executed the
  moment it completes.
- **You always win** — move the mouse and the current batch is abandoned and
  re-observed; `Ctrl-C` stops at the next safe point.
- **Draws on your screen** — `point`, `box`, `arrow` and `say` render on a
  transparent overlay (guide mode explains without ever clicking).
- **Deterministic safety gate** — a plain classifier runs in front of every
  action; modes: `dry-run` (default), `review` (approve sensitive steps),
  `auto`, `guide`. Sensitive typing (send/delete/pay/password/…) and
  `cmd+q`-style chords wait for you.
- **Any model** — one stdlib OpenAI-compatible streaming client: OpenAI,
  OpenRouter, Ollama, LM Studio, vLLM, llama.cpp-server…
- **Instant commands** — "scroll down", "copy", "new tab", "open Safari" run
  with no model call.
- **Tiny footprint** — Python 3.9+, no framework, no Electron, no vendor SDK.

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[macos,text-eyes,test]'

openskydive setup           # find your local model server, test it, save config
openskydive doctor          # check permissions, model config, time a real capture
openskydive demo            # fully offline demo: fake screen + fake model
```

## Use a local model you already have

`openskydive setup` probes the usual OpenAI-compatible local servers —
**Atomic Chat** (`127.0.0.1:1337`), **Ollama** (`11434`), **LM Studio**
(`1234`), **llama.cpp** (`8080`) — picks an installed model, tests three
things, and writes `~/.config/openskydive/config.json` so plain
`openskydive run "..."` uses it from then on:

1. **Text** — does the model answer?
2. **Vision** — does it accept images? If not (many small local models are
   text-only), OpenSkydive switches on **local OCR eyes**: macOS's built-in
   Vision framework reads every on-screen label with its position and gives
   the model a compact `"label" at (x, y)` listing. Fully on-device, ~1 s per
   changed frame, cached by frame.
3. **Thinking** — if the model emits `reasoning_content` (llama.cpp reasoning
   models), `extra_body: {"reasoning_budget": 0}` is saved so thinking stays
   out of the command stream.

Pass `--base-url`/`--model` to `setup` for anything else. Precedence is
flags > environment (`OPENSKYDIVE_BASE_URL`, `OPENSKYDIVE_MODEL`,
`OPENSKYDIVE_API_KEY`/`OPENAI_API_KEY`) > saved config > defaults. Force
either mode per run with `--text-eyes` / `--no-text-eyes`.

Text-eyes is honest about its limits: only readable text is visible to the
model, so unlabelled icons can't be located; keyboard shortcuts, `open_app`,
`open_url`, `scroll` and labelled targets work well. A vision model gives
full-pixel grounding — point `base_url` at any hosted or local VLM when you
have one.

## OpenCode Go (fast, vision-capable)

For real speed, use **OpenCode Go** with `deepseek-v4.1-flash-fast`
("DeepSeek V4.1 Flash 1214 Fast") at `reasoning_effort: "medium"` — a
vision-capable model, so no OCR fallback is needed (one round takes ~1–2 s
instead of tens of seconds on a local 1.7B model).

```bash
openskydive connect --sign-in     # reuse the OpenCode app sign-in on this Mac
openskydive connect --api-key ... # or paste a key from opencode.ai/console
openskydive connect               # saved key, else sign-in, else $OPENCODE_API_KEY
openskydive doctor                # shows provider + connection source
openskydive pill                  # now uses OpenCode Go
```

What `connect` saves to `~/.config/openskydive/config.json`:

```json
{ "provider": "opencode-go",
  "base_url": "https://opencode.ai/inference/go/openai/v1",
  "model": "deepseek-v4.1-flash-fast",
  "reasoning_effort": "medium",
  "text_eyes": false }
```

- **Sign-in reuse**: the OpenCode app stores its OAuth credential in
  `~/.local/share/opencode/opencode.db`; OpenSkydive reads it (read-only) and
  sends it as the bearer token together with `x-opencode-session` and its own
  `User-Agent`, which is what Go expects from non-OpenCode clients. No API key
  is stored in that case.
- **API key**: stored as `api_key` in the config; it takes precedence over the
  sign-in. `OPENCODE_API_KEY` works too.
- **In the pill**: expand the panel (▾) — the provider row shows
  `DeepSeek V4.1 Fast · medium · via OpenCode sign-in`, and **Connect** opens
  a dialog where you can paste an API key, switch to the OpenCode sign-in, or
  open `opencode.ai/console` in your browser to get a key. Changes apply
  immediately to the next request.
- Any other model from the Go lineup works with
  `--model <id> --reasoning-effort low|medium|high`.

`doctor` should report `screen rec.: granted`. For live control macOS also
needs **Accessibility** for your terminal app (System Settings → Privacy &
Security → Accessibility). Without it, clicks and keypresses are silently
ignored by the OS — `doctor` and `run` both warn you.

### Permissions

| Permission | Used for | If missing |
| --- | --- | --- |
| Screen Recording | `screencapture` frames | `capture failed: could not create image from display` |
| Accessibility | posting mouse/keyboard events (Quartz CGEvent) | events are silently dropped; the live run warns |

`pyobjc-framework-Quartz` is optional: without it the tool still plans, but
actions are recorded instead of performed.

## Use it

```bash
# Dry-run (default): the model plans, nothing on your screen is touched.
openskydive run "open Safari and search for red pandas"

# Live, with a human in the loop for risky steps:
openskydive run "..." --mode review

# Live, fully autonomous:
openskydive run "..." --live

# Guide only: point/annotate, never act:
openskydive run "where do I change the chart type?" --mode guide

# Any OpenAI-compatible endpoint:
openskydive run "..." --live \
  --base-url http://127.0.0.1:11434/v1 --model llama3.2-vision   # Ollama

export OPENAI_API_KEY=...            # or OPENSKYDIVE_API_KEY
export OPENSKYDIVE_BASE_URL=...      # default https://api.openai.com/v1
export OPENSKYDIVE_MODEL=gpt-4o      # default gpt-4o
```

Other commands:

```bash
openskydive pill                     # floating desktop pill: talk, it acts and speaks back
openskydive capture --out shot.jpg   # one frame to a file
openskydive doctor                   # diagnostics
openskydive run "scroll down" --voice --live   # needs ffmpeg + local Whisper
```

### The desktop pill

```bash
openskydive pill          # floating widget, top-right; uses your saved local model
openskydive pill --mute   # same, without spoken replies
```

A small always-on-top pill appears in the top-right corner (a native AppKit
overlay window that floats above other apps, including a full-screen editor):

- **Small and draggable.** Collapsed, the pill is 280×44 pt in pure black and
  bright white: a white waveform button, one line of text ("Talk or type…"),
  a white chevron, and nothing else.
  Drag it anywhere from its body (clicks still register on the button,
  chevron, and panel controls). It stays on screen and above full-screen apps.
- **Click the round waveform button and talk.** The button pulses amber with
  animated bars while "Listening…", your words appear as they are transcribed
  on-device (Apple Speech framework; nothing leaves the machine), then a blue
  working state with a stop square while it acts. Click it again to stop; it
  auto-stops listening after 8 s.
- **No mode chip.** The pill just does the task: it defaults to `auto`
  (others remain available via `--mode` or config `mode`: dry-run, review,
  guide).
- **Quiet while it works.** It does not narrate every step or say "working
  on…"; the pill shows progress silently and speaks only the final result
  ("Opened Safari and searched for red pandas"), a safety skip, or a
  permission problem — using in-process speech synthesis that interrupts
  itself when a newer phrase arrives.
- **Click ■ while it works to stop.** You always win.
- **Click the chevron** to expand a panel with the event log, the provider
  row (status dot, `DeepSeek V4.1 Fast · medium`, and a **Connect** pill
  button), a rounded input capsule with a circular send arrow for typed
  requests (Enter sends) and **Quit**; press Esc to hide.
- Interruption, annotations, `say`, `SCREEN UNCHANGED` feedback and the
  safety gate are the same engine as the CLI.

Permissions for the pill:

| Permission | Needed for | Notes |
| --- | --- | --- |
| Microphone | voice input | macOS prompts on first click; without it the panel opens for typing |
| Speech Recognition | on-device transcription | macOS prompts on first use |
| Accessibility | clicking, typing, scrolling | **without it the agent cannot act**; it says so instead of pretending. `open_app`/`open_url` still work (`open` uses LaunchServices). Grant it in System Settings → Privacy & Security → Accessibility for the app that launches the pill (your terminal / Python) |

The pill is started from a terminal (or a launcher script) with
`openskydive pill &`. If a background-launched process's window does not
appear, the AppKit window joins all Spaces at status level so it shows over
full-screen apps too.

### Local server + web UI

```bash
openskydive serve                    # http://127.0.0.1:8765 (loopback only)
openskydive serve --port 9000 --mode guide
```

`serve` keeps a continuous capture feed running and reuses your saved config
(same local model, same OCR eyes). Open the URL for a small web UI: type a
goal, pick a mode, watch streamed events, see the live screen preview, stop
any time. Or drive it over HTTP:

```bash
curl -s localhost:8765/health
curl -s -X POST localhost:8765/jobs -H 'Content-Type: application/json' \
     -d '{"goal":"scroll down the page","mode":"dry-run"}'
curl -s localhost:8765/jobs/<id>          # events + status
curl -s -X POST localhost:8765/run -H 'Content-Type: application/json' \
     -d '{"goal":"scroll down","mode":"dry-run"}'   # synchronous
curl -s -X POST localhost:8765/stop       # or /jobs/<id>/stop
```

Routes: `GET /`, `/health`, `/frame` (current JPEG), `/jobs`, `/jobs/<id>`;
`POST /jobs`, `/run`, `/jobs/<id>/stop`, `/stop`. One job runs at a time
(second submit → `409`). Review mode over HTTP has no interactive approver, so
sensitive steps are denied (fail closed); use `auto` for live or `dry-run` to
plan. The server refuses non-loopback bind addresses because it has no
authentication.

Every session writes a text transcript to `~/.openskydive/transcripts/`
(override with `--transcript-dir`). Screen frames and audio are never saved.

## The command language

The model writes plain text; one command per line. Coordinates are normalized
to `0..1000` on each axis so a plan is independent of display size or Retina
scale.

```text
click X Y [left|right|middle] [count]     double_click X Y
move X Y                                  drag X1 Y1 X2 Y2
scroll up|down|left|right [amount]        wait 500ms | 2s
type "text"                               key [cmd+ctrl+alt+shift+]key
open_app Safari                           open_url https://example.com
point X Y "label"                         box X Y W H "label"   arrow X1 Y1 X2 Y2
say "message"                             clear_overlay
done "summary"                            fail "reason"
```

Prose lines are ignored. A known verb with bad arguments is rejected and fed
back to the model, never guessed.

## How it works

```
 capture thread ──changed frames, timestamped──▶ FrameBuffer
                                                   │
               goal + history + last frames ◀─────┘
                          │
                    planner model (streams one command per line)
                          │ line complete
                          ▼
            parse ─▶ safety gate ─▶ approve? ─▶ executor (CGEvent) ─▶ desktop
                          │                            │
                          └──── overlay (point/box/say)└─ user moved mouse? abort batch
```

| Module | Role |
| --- | --- |
| `openskydive/frames.py` | Display geometry, normalized→point mapping, `FrameBuffer` with change gating and condition-variable wakeups |
| `openskydive/capture.py` | `screencapture` + `sips` capture, continuous `CaptureThread`, `SyntheticCapture` for tests, permission probes |
| `openskydive/commands.py` | Command grammar, streaming line splitter, strict argument validation |
| `openskydive/safety.py` | Risk classifier, modes, gate with optional approver (fail-closed) |
| `openskydive/executor.py` | Quartz CGEvent backend, `NullBackend` for tests, user-mouse-movement detection, stop flag |
| `openskydive/llm.py` | Stdlib OpenAI-compatible SSE client yielding complete lines, `extra_body` merging; `ScriptedClient` for offline runs |
| `openskydive/planner.py` | Vision prompt (frames with relative ages, history, change feedback) and text-only OCR prompt |
| `openskydive/engine.py` | Observe → plan → act loop with interruption, annotation handling and optional OCR eyes |
| `openskydive/eyes.py` | On-device macOS Vision OCR screen→text fallback for text-only models, cached per frame |
| `openskydive/config.py` | Persisted `~/.config/openskydive/config.json` settings |
| `openskydive/opencode_go.py` | OpenCode Go provider: API key / local OpenCode sign-in, required headers, session id, default model + reasoning effort |
| `openskydive/server.py` | Loopback HTTP server, job runner, and single-page web UI (`serve`) |
| `openskydive/pill.py` | Native AppKit floating pill: drawing, click hit-testing, text box, voice/job wiring (`pill`) |
| `openskydive/speech_io.py` | Mic permission + AVAudioRecorder capture, on-device Speech transcription, interruptible in-process TTS |
| `openskydive/narration.py` | Turns engine events into short spoken lines; mode cycling |
| `openskydive/overlay.py` | Tkinter transparent overlay + recording `NullOverlay`; CLI (`setup`, `connect`, `doctor`, `run`, `pill`, `serve`, `capture`, `demo`) |
| `openskydive/voice.py` | Instant spoken commands, optional record/transcribe, `say` speech output |
| `openskydive/transcript.py` | Markdown session transcripts |

## Testing

```bash
pytest                       # 109 offline tests, no display/key/network needed
openskydive demo             # scripted end-to-end run through the real engine
```

The offline suite covers: command parsing (valid, malformed, prose, fenced,
bulleted), geometry mapping and clamping, change-gated buffering and wakeups,
risk classification and every mode, the engine (coordinates, streaming,
gating, dry-run, guide annotations, fail/max-step, user interruption), prompt
construction, SSE stream chunking and auth/headers, instant commands, the
text-only OCR prompt path and eyes cache, config round-trip and precedence,
event narration, the speaker queue/interruption, Accessibility gating, the
local server endpoints, and the CLI demo.

An end-to-end check against the real machine is also possible without an API
key: point `--base-url` at a local server that returns canned SSE chunks. In
dry-run, the log shows the planned click blocked by the gate and the pointer
never moves. Live input needs Accessibility; verify posting with
`openskydive doctor` first.

## Limitations (honest)

- **Not Skydive's speed.** Skydive streams live video, audio tokens and uses a
  dedicated model stack. This tool sends the changed-frame sequence per model
  round to an ordinary vision model, sampled at ~2 fps by default. Model
  round-trips dominate latency.
- **No realtime voice.** Voice input is record-then-transcribe with a local
  Whisper; replies by text or macOS `say`. No barge-in.
- **Classifiers, not semantics.** The safety gate is substring/pattern based.
  Use `review` or `dry-run` on anything you care about.
- **macOS first.** Capture (`screencapture`/`sips`) and input (Quartz CGEvent)
  are macOS implementations behind small interfaces; ports are welcome.
- **Weak vision models mis-ground clicks.** The gate and change-feedback
  catch some no-ops, not bad judgement. A strong vision model matters.

## License

MIT — see [LICENSE](LICENSE).
