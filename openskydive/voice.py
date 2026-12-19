"""Voice in and out.

- ``speak`` uses the built-in macOS ``say`` command (offline, no key).
- ``listen_once`` records with ``ffmpeg``/``sox`` if present and transcribes
  with a local Whisper server or the ``whisper`` CLI if installed; otherwise
  it raises with install instructions. Speech never leaves the machine unless
  the user explicitly configures a remote endpoint.
- ``instant_command`` handles trivial spoken commands ("scroll down", "open
  Safari", "type hello") with no model call at all — the fast path other
  Skydive clones use. Anything else is left for the planner.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

from .commands import Command


class VoiceError(RuntimeError):
    pass


def speak(text: str, rate: int = 180) -> bool:
    """Speak text aloud with macOS ``say``. Returns False if unavailable."""
    if not text.strip():
        return True
    say = shutil.which("say")
    if not say:
        return False
    try:
        subprocess.Popen([say, "-r", str(rate), text],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class SpokenResult:
    text: str
    command: Optional[Command] = None
    handled_instantly: bool = False


_EDIT_CHORDS = {
    "copy": "cmd+c", "paste": "cmd+v", "undo": "cmd+z",
    "redo": "cmd+shift+z", "select all": "cmd+a", "save": "cmd+s",
}
_TAB_CHORDS = {
    "next tab": "ctrl+tab", "previous tab": "ctrl+shift+tab",
    "new tab": "cmd+t",
}


def instant_command(text: str, center: tuple = (500, 500)) -> Optional[Command]:
    """Map a trivial spoken phrase to a command, or None for the planner."""
    t = text.strip().lower().rstrip(".!")
    if not t:
        return None
    if t in _EDIT_CHORDS:
        return Command("key", (_EDIT_CHORDS[t],), f"spoken: {text}")
    if t in _TAB_CHORDS:
        return Command("key", (_TAB_CHORDS[t],), f"spoken: {text}")
    if t in ("zoom in", "zoom out"):
        chord = "cmd+=" if t == "zoom in" else "cmd+-"
        return Command("key", (chord,), f"spoken: {text}")

    m = re.match(r"^scroll (down|up|left|right)(?: a bit)?$", t)
    if m:
        return Command("scroll", (m.group(1), 3), f"spoken: {text}")
    if t == "scroll":
        return Command("scroll", ("down", 3), f"spoken: {text}")

    m = re.match(r"^(?:open|launch) (.+)$", t)
    if m:
        app = m.group(1).strip().title()
        return Command("open_app", (app,), f"spoken: {text}")

    m = re.match(r"^(?:type|write) (.+)$", text.strip(), re.IGNORECASE)
    if m:
        return Command("type", (m.group(1),), f"spoken: {text}")

    m = re.match(r"^(?:press|hit) (.+)$", t)
    if m:
        key = m.group(1).replace(" ", "+")
        return Command("key", (key,), f"spoken: {text}")

    if t.endswith("here") or t in ("click centre", "click center", "click middle", "click"):
        x, y = center
        return Command("click", (x, y, "left", 1), f"spoken: {text}")

    return None


def record_seconds(seconds: float = 5.0) -> str:
    """Record mic audio to a temp WAV. Requires ffmpeg or sox."""
    rec = shutil.which("ffmpeg") or shutil.which("sox")
    if not rec:
        raise VoiceError(
            "No audio recorder found. Install ffmpeg (`brew install ffmpeg`) "
            "or sox, or just type your request."
        )
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="openskydive-mic-")
    import os
    os.close(fd)
    if "ffmpeg" in rec:
        cmd = [rec, "-y", "-f", "avfoundation", "-i", ":0",
               "-t", str(int(seconds)), path]
    else:
        cmd = [rec, "-d", str(int(seconds)), path]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise VoiceError("microphone recording failed (check microphone permission)")
    return path


def transcribe_wav(path: str) -> str:
    """Transcribe with a local Whisper: CLI if present, else local server."""
    whisper = shutil.which("whisper")
    if whisper:
        proc = subprocess.run(
            [whisper, path, "--output_format", "txt", "--output_dir",
             tempfile.gettempdir(), "--fp16", "False"],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode == 0:
            out = path.rsplit(".", 1)[0] + ".txt"
            try:
                with open(out, encoding="utf-8") as fh:
                    return fh.read().strip()
            except OSError:
                pass
    # Local faster-whisper / whisper-server on 127.0.0.1:8080 (OpenAI-compatible)
    try:
        import urllib.request
        boundary = "----openskydive"
        with open(path, "rb") as fh:
            data = fh.read()
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode() + data + (
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'
            f"--{boundary}--\r\n"
        ).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:8080/v1/audio/transcriptions",
            data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode())["text"].strip()
    except Exception as exc:
        raise VoiceError(
            "No local Whisper found. Install the whisper CLI "
            "(`pip install openai-whisper`) or run a local transcription "
            "server on 127.0.0.1:8080, or just type your request."
        ) from exc


def listen_once(seconds: float = 5.0) -> SpokenResult:
    path = record_seconds(seconds)
    text = transcribe_wav(path)
    return SpokenResult(text=text, command=instant_command(text),
                        handled_instantly=instant_command(text) is not None)
