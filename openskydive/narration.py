"""Turn engine events into short phrases the pill shows and speaks aloud.

Engine events are terse diagnostics ("  ▶ click 500 400 (left) -> clicked …").
The pill wants something a person would say out loud. ``humanize`` maps an
event to one spoken phrase or ``None`` when there is nothing worth saying
(round headers, waits, internal bookkeeping).
"""

from __future__ import annotations

import re
from typing import Optional


def _short(text: str, limit: int = 70) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _phrase_for_cmd(cmd: str) -> str:
    """Describe a command in the present progressive: 'click 10 20' -> 'Clicking at 10, 20'."""
    cmd = cmd.strip()
    head, _, rest = cmd.partition(" ")
    rest = rest.strip()

    if head == "click":
        m = re.match(r"(\d+)\s+(\d+)(?:\s+(\w+))?(?:\s+(\d+))?", rest)
        if m:
            x, y, button, count = m.groups()
            where = f"at {x}, {y}"
            if button and button != "left":
                return f"{button.capitalize()}-clicking {where}"
            if count and count != "1":
                return f"Clicking {where} {count} times"
            return f"Clicking {where}"
        return "Clicking"
    if head == "double_click":
        m = re.match(r"(\d+)\s+(\d+)", rest)
        return f"Double-clicking at {m.group(1)}, {m.group(2)}" if m else "Double-clicking"
    if head == "move":
        m = re.match(r"(\d+)\s+(\d+)", rest)
        return f"Moving the pointer to {m.group(1)}, {m.group(2)}" if m else "Moving the pointer"
    if head == "drag":
        return "Dragging"
    if head == "scroll":
        direction = rest.split()[0] if rest else "down"
        return f"Scrolling {direction}"
    if head == "type":
        m = re.match(r'"(.*)"$', rest)
        text = m.group(1) if m else rest
        return f"Typing {_short(text, 60)!r}" if text else "Typing"
    if head == "key":
        return f"Pressing {rest.replace('+', ' ')}"
    if head == "wait":
        return "Waiting"
    if head == "open_app":
        return f"Opening {rest}"
    if head == "open_url":
        return f"Opening {_short(rest, 50)}"
    if head == "say":
        m = re.match(r"'(.*)'$", rest) or re.match(r'"(.*)"$', rest)
        return m.group(1) if m else rest
    if head == "point":
        m = re.match(r"(\d+)\s+(\d+)\s*(?:'(.*)'|\"(.*)\")?", rest)
        if m and (m.group(3) or m.group(4)):
            return f"Pointing at {m.group(3) or m.group(4)}"
        return "Pointing at the screen"
    if head == "box":
        m = re.match(r"\d+\s+\d+\s+\d+\s+\d+\s*(?:'(.*)'|\"(.*)\")?", rest)
        if m and (m.group(1) or m.group(2)):
            return f"Showing a box around {m.group(1) or m.group(2)}"
        return "Showing a box"
    if head == "arrow":
        return "Drawing an arrow"
    if head == "clear_overlay":
        return "Clearing the drawing"
    return ""


def humanize(event: str) -> Optional[str]:
    """Engine event text -> one short spoken/showable phrase, or None."""
    raw = event.rstrip("\n")
    s = raw.strip()
    if not s:
        return None
    if s.startswith("[round"):
        return None
    if s.startswith("!"):
        return None
    if s.startswith("goal:"):
        m = re.match(r"goal:\s*(.*?)\s*\(mode=([^)]+)\)\s*$", s)
        if m:
            return f"Working on: {_short(m.group(1), 60)}"
        return _short(s, 70)
    if s.startswith("✎"):
        phrase = _phrase_for_cmd(s[1:].strip())
        return phrase or None
    if s.startswith("▶"):
        body = s[1:].strip()
        cmd, _, detail = body.partition(" -> ")
        if cmd.startswith("wait"):
            return None
        if detail.startswith("error:"):
            return f"That didn't work: {_short(detail[6:], 60)}"
        if "Accessibility permission not granted" in detail:
            return ("I can't click or type yet — Accessibility permission is off. "
                    "Turn it on in System Settings, Privacy and Security, Accessibility.")
        if detail == "user moved the mouse":
            return "You took over, so I stopped."
        if detail.startswith("stopped by user") or detail == "wait interrupted":
            return None
        return _phrase_for_cmd(cmd) or None
    if s.startswith("✗"):
        body = s[1:].strip()
        if body.startswith("blocked "):
            body = body[len("blocked "):]
        cmd, _, reason = body.partition(": ")
        if "dry-run" in reason:
            return f"Dry run — I would be {_phrase_for_cmd(cmd).lower()}, but I'm not touching anything."
        if "needs approval" in reason or "denied" in reason:
            return f"Skipped for safety: {_phrase_for_cmd(cmd).lower() or cmd}."
        if "guide mode" in reason:
            return None
        return f"Blocked: {_short(reason or cmd, 60)}"
    if s.startswith("⏸") or "interrupted by user" in s:
        return "You interrupted me — looking again."
    if s.startswith("done:"):
        summary = s[len("done:"):].strip()
        return _short(summary, 90) if summary else "Done."
    if s.startswith("fail:"):
        reason = s[len("fail:"):].strip()
        return f"I couldn't do that: {_short(reason, 80)}" if reason else "I couldn't do that."
    if s.startswith("stop requested") or s.startswith("Stopping"):
        return "Stopping."
    if s.startswith("Mode:"):
        return s
    return None


def visible_in_log(event: str) -> bool:
    """Whether an event belongs in the pill's expandable log panel."""
    s = event.strip()
    if not s or s.startswith("[round") or s.startswith("!"):
        return False
    return True


def should_speak(event: str) -> bool:
    """Whether an engine event should be spoken aloud by the pill.

    Quiet while working: action chatter ("clicked at 120, 50", "Working on…")
    updates the pill visually but is not spoken. Only the final outcome, a
    safety block that skipped something, or a permission problem is voiced.
    """
    s = event.strip()
    if s.startswith(("done:", "fail:")):
        return True
    if s.startswith("✗"):
        return "dry-run" not in s  # dry-run: no speech until the final summary
    if "Accessibility permission not granted" in s:
        return True
    return False


def mode_cycle(current: str, allowed: tuple = ("dry-run", "review", "auto", "guide")) -> str:
    if current not in allowed:
        return allowed[0]
    return allowed[(allowed.index(current) + 1) % len(allowed)]
