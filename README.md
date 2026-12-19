<div align="center">

<img src="docs/pill.png" alt="Skyfly pill" width="560">

# Skyfly

**An open-source, real-time computer-use agent for macOS.**
Talk to a tiny floating pill. It sees your screen, does the task, and tells you what happened.

[![CI](https://github.com/mulumex/skyfly/actions/workflows/ci.yml/badge.svg)](https://github.com/mulumex/skyfly/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-white.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-white.svg)](pyproject.toml)
[![Platform: macOS](https://img.shields.io/badge/platform-macOS-black.svg)](#requirements)
[![Any OpenAI-compatible model](https://img.shields.io/badge/models-Fireworks%20AI%20%C2%B7%20OpenCode%20Go%20%C2%B7%20local-white.svg)](#bring-a-model)

</div>

> **Skyfly** is the project hosted at [github.com/mulumex/skyfly](https://github.com/mulumex/skyfly);
> the Python package and CLI are named **`openskydive`**.
> It is an independent, open-source take on the *idea* behind OpenAI's Skydive — a continuous
> screen feed, actions that stream while the model is still thinking, and a user who can
> interrupt at any moment. It shares no code with Skydive and talks to no OpenAI servers.
> See [RESEARCH.md](RESEARCH.md) for a survey of how other projects rebuilt the idea.

---

## What it does

- **A tiny desktop pill.** 280×44 pt, pure black and bright white, always on top (even over full-screen apps), and draggable anywhere. Click the waveform button and talk — or expand it and type.
- **It just does the task.** It works quietly, showing progress on the pill without narrating every click, then says the outcome: *"Opened Safari and searched for red pandas."* Stop it any time with the same button.
- **Sees your screen.** A background thread captures the display and keeps only changed frames. Vision models get real screenshots; text-only local models get an on-device OCR "eyes" fallback (macOS Vision framework).
- **Acts while the model is still writing.** The planner writes one command per line (`click 512 318`, `type "hello"`, `key cmd+t`, `scroll down 3`, …) and each line is parsed, safety-checked and executed the moment it completes.
- **Grounded clicks.** Every frame sent to the model carries a faint 0–1000 coordinate grid with 200/400/600/800 labels so targets can be located precisely. Normalized coordinates are mapped with the *real display size in points* (not the downscaled screenshot size), and after each acting round the engine waits for a capture taken after the action had time to land before planning again. `open_app` reports failures instead of claiming success.
- **You always win.** Move the mouse and the current batch is abandoned and re-observed once; `Esc` hides the panel; the ■ button stops the job.
- **Deterministic safety gate.** A plain risk classifier runs in front of every action — no model judging itself. Modes: `auto` (default for the pill), `review` (approve sensitive steps), `dry-run` (plan only), `guide` (point/annotate, never act).
- **Bring any model.** First-class [Fireworks AI](#fireworks-ai) and [OpenCode Go](#opencode-go) support, local llama.cpp / Ollama / LM Studio with an OCR fallback, or any OpenAI-compatible endpoint. No vendor SDKs — one small stdlib streaming client.
- **More than a pill.** A full CLI, a loopback HTTP API with a web UI, instant no-model commands, a Markdown transcript per session, and 125 offline tests.

<p align="center">
  <img src="docs/pill-expanded.png" alt="Skyfly pill expanded: event log, provider row with Connect, text input" width="420">
</p>

<p align="center"><sub>The expanded panel: event log, provider status + Connect, typed input. No mode chip — the pill just works.</sub></p>

---

## Requirements

- macOS 14+ (capture uses `screencapture`/`sips`, input uses Quartz `CGEvent`, the pill uses AppKit via pyobjc)
- Python 3.9+
- An API key for a hosted vision model (**Fireworks AI** recommended) *or* a local OpenAI-compatible server (Ollama, LM Studio, llama.cpp, Atomic Chat)

## Install

```bash
git clone https://github.com/mulumex/skyfly && cd skyfly
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[pill,text-eyes,test]'

openskydive doctor     # permissions, model, timed screen capture
openskydive demo       # 100% offline: fake screen + fake model, no key needed
```

`doctor` should report `screen rec.: granted`. For live control, macOS also needs
**Accessibility** for the app that launches the CLI (System Settings → Privacy & Security →
Accessibility). Without it the agent will not pretend: it says the permission is missing
(and offers macOS's prompt) instead of clicking into the void. Opening apps and URLs still
works without it because that uses LaunchServices (`open`).

---

## Bring a model

### Fireworks AI

[Fireworks AI](https://fireworks.ai) serves open models — including vision-language models
such as **DeepSeek V4.1 Flash** (`accounts/fireworks/models/deepseek-v4p1-flash`), Kimi K3,
GLM 5.3 Flash, MiniMax M3.1 Flash and Qwen3.8 Max — through an OpenAI-compatible API.
Skyfly talks to it directly: screenshots go to the model as images, commands come back
as a stream, and nothing else is needed.

```bash
export FIREWORKS_API_KEY=fw_...            # https://fireworks.ai/account/api-keys

openskydive connect --provider fireworks \
  --model accounts/fireworks/models/deepseek-v4p1-flash

openskydive pill                           # now runs on Fireworks AI
# or one-off, without saving a config:
openskydive run "open TextEdit and type hello" --live \
  --provider fireworks --api-key "$FIREWORKS_API_KEY" \
  --model accounts/fireworks/models/deepseek-v4p1-flash
```

`connect --provider fireworks` pings the model (and checks image support), then saves
`provider`, `base_url`, `model` and `api_key` to `~/.config/openskydive/config.json`.
Pick any model id from `https://api.fireworks.ai/inference/v1/models`. `FIREWORKS_API_KEY`
is only ever read when the Fireworks provider (or `api.fireworks.ai` base URL) is selected.

### OpenCode Go

OpenCode Go's **`deepseek-v4.1-flash-fast`** ("DeepSeek V4.1 Flash 1214 Fast") at
`reasoning_effort: medium` is another fast, vision-capable option:

```bash
openskydive connect --sign-in      # reuse the OpenCode app sign-in on this Mac (read-only)
openskydive connect --api-key ...  # or a key from opencode.ai/console
openskydive pill
```

`connect` reads the OpenCode app's own OAuth credential from
`~/.local/share/opencode/opencode.db` (read-only) and sends it with the
`x-opencode-session` header Go expects. An API key, if given, takes precedence;
`OPENCODE_API_KEY` also works. Inside the pill, the **Connect** button opens a dialog to
paste a key, switch to the sign-in, or open the console in your browser.

### Local models (anything OpenAI-compatible)

```bash
openskydive setup     # probes Atomic Chat (1337), Ollama (11434), LM Studio (1234), llama.cpp (8080)
```

`setup` tests three things and saves the result:

1. **Text** — does the model answer?
2. **Vision** — does it accept images? If not, Skyfly enables **local OCR eyes**: macOS's
   built-in Vision framework reads every on-screen label with its position and gives the
   text model a compact `"label" at (x, y)` listing. Fully on-device, ~1 s per changed
   frame, cached by frame. Only readable text is visible this way (unlabelled icons are
   not), so prefer a vision model for real desktop work.
3. **Thinking** — models that emit `reasoning_content` get `reasoning_budget: 0` so their
   chain-of-thought stays out of the command stream.

Precedence is always: flags > environment (`OPENSKYDIVE_PROVIDER`, `OPENSKYDIVE_BASE_URL`,
`OPENSKYDIVE_MODEL`, `OPENSKYDIVE_API_KEY`) > saved config > defaults.

---

## Use it

### The desktop pill

```bash
openskydive pill          # floating widget, top-right, uses your saved model
openskydive pill --mute   # same, without spoken replies
```

- **Click the waveform button and talk.** It pulses and animates while "Listening…",
  shows your words as they transcribe on-device (Apple Speech framework), then switches to
  a blue working state. Click again to finish early; it auto-stops at 8 s.
- **Quiet while working.** No "Working on…" and no "Clicked at 120, 50" out loud — progress
  is shown on the pill, and only the final result (or a safety skip / permission problem)
  is spoken aloud.
- **Drag it** anywhere from its body; it clamps to the screen edges and floats above
  full-screen apps.
- **Expand it** with the chevron: event log, provider status + **Connect**, a rounded text
  capsule with a send arrow (Enter sends), and **Quit**. `Esc` collapses it.
- **Permissions:** Screen Recording (frames), Accessibility (clicks/keys), Microphone
  (voice input), Speech Recognition (on-device transcription). Each is requested by macOS
  on first use; if the mic isn't available, the panel opens for typing instead.

### CLI

```bash
openskydive run "open Safari and search for red pandas"            # dry-run: plan only
openskydive run "..." --live                                        # auto: actually act
openskydive run "..." --mode review                                 # approve sensitive steps
openskydive run "..." --mode guide                                  # point & annotate, never act
openskydive run "..." --live --provider fireworks \
  --model accounts/fireworks/models/deepseek-v4p1-flash
openskydive capture --out shot.jpg
openskydive doctor
```

Every session writes a text transcript to `~/.openskydive/transcripts/`
(`--transcript-dir` to change it). Screen frames and audio are never persisted.

### Local server + web UI

```bash
openskydive serve                      # http://127.0.0.1:8765 (loopback only)
```

Serves a single-page UI (goal box, mode selector, streamed events, live screen preview,
stop button) and a JSON API: `GET /health`, `/frame`, `/jobs`, `/jobs/<id>`;
`POST /jobs`, `/run`, `/stop`, `/jobs/<id>/stop`. One job at a time; non-loopback bind
addresses are refused because the server has no authentication.

### Instant commands (no model call)

Trivial phrases — "scroll down", "copy", "new tab", "open Safari", "type hello" — run in
milliseconds through the same safety gate, without touching the model.

---

## How it works

```mermaid
flowchart LR
    S[Screen] -->|screencapture, changed frames + timestamps| B[FrameBuffer]
    M[Microphone] -->|on-device Speech| T[Transcript]
    B --> P[Planner model<br/>Fireworks AI / OpenCode Go / local]
    T --> E
    P -->|one command per line, streamed| E[Engine]
    E --> G{Deterministic<br/>safety gate}
    G -->|allowed / approved| X[Executor<br/>Quartz CGEvent]
    G -->|blocked| L[Log / speak why]
    X --> S
    E -.->|point · box · arrow · say| O[Overlay]
    U[You: move mouse, Stop, Esc] -.-> E
```

| Module | Role |
| --- | --- |
| `openskydive/pill.py` | Native AppKit floating pill: drawing, drag/click hit-testing, text box, Connect dialog, voice + job wiring (`pill`) |
| `openskydive/engine.py` | Observe → plan → act loop: streaming execution, interruption, annotations, OCR eyes option |
| `openskydive/commands.py` | Command grammar (normalized 0–1000 coords), streaming line splitter, strict validation |
| `openskydive/safety.py` | Risk classifier, modes, gate with optional approver (fail-closed) |
| `openskydive/executor.py` | Quartz CGEvent backend, user-mouse takeover detection, Accessibility gating, stop flag |
| `openskydive/capture.py` | `screencapture` + `sips` capture, continuous `CaptureThread`, permission probes |
| `openskydive/frames.py` | Display geometry (pixels ↔ points ↔ 0–1000), change-gated `FrameBuffer` |
| `openskydive/planner.py` | Vision prompt and text-only OCR prompt builders |
| `openskydive/llm.py` | Stdlib OpenAI-compatible SSE client (extra headers/body) + scripted fake for offline runs |
| `openskydive/eyes.py` | On-device macOS Vision OCR fallback for text-only models |
| `openskydive/speech_io.py` | Mic permission + AVAudioRecorder, on-device Speech transcription, in-process interruptible TTS |
| `openskydive/narration.py` | Engine events → human phrases; speak-only-final policy; mode cycling |
| `openskydive/opencode_go.py` · `openskydive/fireworks.py` | Provider presets: base URL, auth, headers, default model |
| `openskydive/config.py` | Persisted `~/.config/openskydive/config.json` |
| `openskydive/server.py` | Loopback HTTP server + job runner + web UI (`serve`) |
| `openskydive/overlay.py` · `openskydive/voice.py` · `openskydive/transcript.py` | Tk annotation overlay, instant commands/record helper, Markdown transcripts |

### The command language

The model answers in plain text, one command per line. Coordinates are normalized to
`0..1000` so the same plan works on any display size or Retina scale. Prose lines are
ignored; a known verb with bad arguments is rejected and fed back to the model, never
guessed.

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

### Safety & privacy

- **Deterministic gate, not vibes.** Typed text containing send/delete/pay/password/…
  and chords like `cmd+q` are classified before execution. `review` waits for a human;
  without an approver those steps are denied (fail closed). `dry-run` and `guide` never
  act; `auto` acts and still lets you interrupt.
- **Honest about permissions.** Without Accessibility, CGEvent commands fail with a clear
  reason (and a prompt) instead of silently doing nothing.
- **Local by default where possible.** OCR, transcription and speech synthesis run
  on-device. Frames are only sent to the model provider you configure (Fireworks AI,
  OpenCode Go, or your own local server).
- **No media retained.** Sessions keep a text transcript only; screen frames and audio
  are never written to disk by Skyfly.
- **Loopback only.** `serve` refuses non-loopback bind addresses and has no auth — use an
  SSH tunnel or Tailscale if you need remote access.

---

## Testing

```bash
pytest           # 125 offline tests — no display, network, API key or permissions needed
openskydive demo # scripted end-to-end run through the real engine
```

Coverage includes command parsing (valid, malformed, prose, fenced, bulleted), geometry
mapping, change-gated buffering and wakeups, risk classification and every mode, the
engine (streaming execution, gating, dry-run, guide annotations, fail/max-step, user
takeover — including the single-interruption regression), prompt construction, SSE
streaming, provider presets and headers (Fireworks AI, OpenCode Go), text-eyes prompting
and caching, event narration + speak-only-final policy, the speaker queue, Accessibility
gating, the HTTP server endpoints, coordinate-grid grounding, display-point
mapping (regression test for the 1280×832 vs 1470×956 click offset), fresh-frame
waits, and the CLI demo.

Live checks: `openskydive doctor` times a real capture and pings your configured model; an
end-to-end dry-run against a local fake SSE server verifies real frames reach the model and
dry-run blocks clicks without moving the pointer.

## Limitations (honest)

- **Not Skydive's speed or stack.** No live video/audio token streaming and no activation
  probes; a public vision model is called once per round with the changed frames. Fast
  models (DeepSeek V4.1 Flash on Fireworks, for example) bring a round down to ~1 s.
- **The gate is a classifier.** Substring/pattern based, not semantic. Use `review` or
  `dry-run` for anything you care about.
- **macOS-first.** Capture, input, OCR, speech and the pill are macOS implementations
  behind small interfaces; ports are welcome.
- **Weak vision models mis-ground clicks.** Screen-changed feedback catches no-ops, not
  bad judgement. Pick a capable vision model.
- **The local text-only OCR path sees text only.** Unlabelled icons can't be located.

## License

MIT © Skyfly contributors — see [LICENSE](LICENSE).

*Skyfly / OpenSkydive is an independent project, not affiliated with or endorsed by OpenAI,
Fireworks AI, or OpenCode. OpenAI, ChatGPT, Skydive, Fireworks AI and OpenCode are
trademarks of their respective owners.*
