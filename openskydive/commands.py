"""The command language the model writes.

The model answers with plain text, one command per line::

    click 512 318
    type "hello world"
    key cmd+t

Each line is parsed the moment it is complete and executed while the model is
still writing the next one. Prose lines (anything that does not start with a
known verb) are ignored so the model can think out loud; a known verb with bad
arguments is an error, never a guess.

Coordinates are normalized to 0..1000 on each axis so the same plan works on
any display size.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

VERBS = {
    "click",
    "double_click",
    "move",
    "drag",
    "scroll",
    "type",
    "key",
    "wait",
    "open_app",
    "open_url",
    "say",
    "point",
    "box",
    "arrow",
    "clear_overlay",
    "done",
    "fail",
}

MODIFIERS = {"cmd", "ctrl", "alt", "shift", "fn"}

# Accepted virtual key names (beyond single characters).
NAMED_KEYS = {
    "enter",
    "return",
    "tab",
    "space",
    "escape",
    "esc",
    "backspace",
    "delete",
    "forward_delete",
    "up",
    "down",
    "left",
    "right",
    "home",
    "end",
    "pageup",
    "pagedown",
    "insert",
    *(f"f{i}" for i in range(1, 13)),
}

_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_FENCE = re.compile(r"^\s*```")


class CommandError(ValueError):
    """A known command verb was used with malformed arguments."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(f"{message}: {raw!r}")
        self.raw = raw


@dataclass(frozen=True)
class Command:
    kind: str
    args: tuple
    raw: str

    def describe(self) -> str:
        if self.kind == "type":
            text = self.args[0]
            short = text if len(text) <= 60 else text[:57] + "..."
            return f'type "{short}"'
        if self.kind in ("say", "done", "fail"):
            return f"{self.kind} {self.args[0]!r}"
        if self.kind == "key":
            return f"key {self.args[0]}"
        if self.kind in ("point", "box", "arrow"):
            return f"{self.kind} {' '.join(str(a) for a in self.args)}"
        if self.kind == "click":
            x, y, button, count = self.args
            suffix = "" if count == 1 else f" x{count}"
            return f"click {x} {y} ({button}{suffix})"
        return f"{self.kind} {' '.join(str(a) for a in self.args)}".strip()


def _int(token: str, raw: str, low: int = 0, high: int = 1000) -> int:
    try:
        value = int(token)
    except (TypeError, ValueError):
        raise CommandError(f"expected an integer, got {token!r}", raw)
    if not (low <= value <= high):
        raise CommandError(f"value {value} outside {low}..{high}", raw)
    return value


def _quoted(rest: str, raw: str) -> str:
    rest = rest.strip()
    if len(rest) < 2 or not (rest.startswith('"') and rest.endswith('"')):
        raise CommandError('expected a double-quoted string', raw)
    try:
        text = json.loads(rest)
    except json.JSONDecodeError:
        # Fall back to simple unquoting for strings JSON does not accept.
        text = rest[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if not isinstance(text, str):
        raise CommandError("expected a string", raw)
    return text


def parse_line(line: str) -> Optional[Command]:
    """Parse one line.

    Returns ``None`` for blank lines, fences and prose. Raises
    :class:`CommandError` when a line starts with a known verb but cannot be
    understood.
    """
    raw = line.rstrip("\n")
    line = _FENCE.sub("", raw).strip()
    if not line:
        return None
    line = _BULLET.sub("", line).strip()
    if not line:
        return None
    head, _, rest = line.partition(" ")
    verb = head.rstrip(":").lower()
    if verb not in VERBS:
        return None
    rest = rest.strip()

    if verb == "click":
        parts = rest.split()
        if len(parts) < 2:
            raise CommandError("click needs x y", raw)
        x, y = _int(parts[0], raw), _int(parts[1], raw)
        button = "left"
        count = 1
        for extra in parts[2:]:
            if extra in ("left", "right", "middle"):
                button = extra
            elif extra.isdigit():
                count = _int(extra, raw, 1, 3)
            else:
                raise CommandError(f"unexpected token {extra!r}", raw)
        return Command(verb, (x, y, button, count), raw)

    if verb == "double_click":
        parts = rest.split()
        if len(parts) < 2:
            raise CommandError("double_click needs x y", raw)
        return Command(verb, (_int(parts[0], raw), _int(parts[1], raw)), raw)

    if verb == "move":
        parts = rest.split()
        if len(parts) < 2:
            raise CommandError("move needs x y", raw)
        return Command(verb, (_int(parts[0], raw), _int(parts[1], raw)), raw)

    if verb == "drag":
        parts = rest.split()
        if len(parts) < 4:
            raise CommandError("drag needs x1 y1 x2 y2", raw)
        return Command(
            verb, tuple(_int(p, raw) for p in parts[:4]), raw
        )

    if verb == "scroll":
        parts = rest.split()
        if not parts:
            raise CommandError("scroll needs a direction", raw)
        direction = parts[0].lower()
        if direction not in ("up", "down", "left", "right"):
            raise CommandError(f"bad scroll direction {direction!r}", raw)
        amount = _int(parts[1], raw, 1, 50) if len(parts) > 1 else 3
        return Command(verb, (direction, amount), raw)

    if verb == "type":
        if not rest:
            raise CommandError("type needs text", raw)
        return Command(verb, (_quoted(rest, raw),), raw)

    if verb == "key":
        chord = rest.replace(" ", "").lower()
        if not chord:
            raise CommandError("key needs a chord", raw)
        *mods, key = chord.split("+")
        for mod in mods:
            if mod not in MODIFIERS:
                raise CommandError(f"unknown modifier {mod!r}", raw)
        if not key or (len(key) != 1 and key not in NAMED_KEYS):
            raise CommandError(f"unknown key {key!r}", raw)
        return Command(verb, (chord,), raw)

    if verb == "wait":
        token = rest.split()[0] if rest else "500"
        match = re.fullmatch(r"(\d+)(ms|s)?", token)
        if not match:
            raise CommandError(f"bad duration {token!r}", raw)
        ms = int(match.group(1))
        if match.group(2) == "s":
            ms *= 1000
        if ms > 60_000:
            raise CommandError("wait is capped at 60s", raw)
        return Command(verb, (ms,), raw)

    if verb == "open_app":
        if not rest:
            raise CommandError("open_app needs an app name", raw)
        return Command(verb, (rest,), raw)

    if verb == "open_url":
        if not rest:
            raise CommandError("open_url needs a URL", raw)
        if not re.match(r"^https?://", rest):
            raise CommandError("only http(s) URLs are allowed", raw)
        return Command(verb, (rest,), raw)

    if verb in ("say",):
        return Command(verb, (_quoted(rest, raw),), raw)

    if verb in ("done", "fail"):
        summary = rest.strip()
        if summary.startswith('"'):
            summary = _quoted(summary, raw)
        return Command(verb, (summary or verb,), raw)

    if verb == "point":
        parts = rest.split(maxsplit=2)
        if len(parts) < 2:
            raise CommandError("point needs x y [label]", raw)
        label = ""
        if len(parts) == 3:
            label = _quoted(parts[2], raw) if parts[2].startswith('"') else parts[2]
        return Command(verb, (_int(parts[0], raw), _int(parts[1], raw), label), raw)

    if verb == "box":
        parts = rest.split(maxsplit=4)
        if len(parts) < 4:
            raise CommandError("box needs x y w h [label]", raw)
        label = ""
        if len(parts) == 5:
            label = _quoted(parts[4], raw) if parts[4].startswith('"') else parts[4]
        return Command(
            verb,
            tuple(_int(p, raw) for p in parts[:4]) + (label,),
            raw,
        )

    if verb == "arrow":
        parts = rest.split()
        if len(parts) < 4:
            raise CommandError("arrow needs x1 y1 x2 y2", raw)
        return Command(verb, tuple(_int(p, raw) for p in parts[:4]), raw)

    if verb == "clear_overlay":
        return Command(verb, (), raw)

    return None  # pragma: no cover - VERBS is exhaustive above


def split_stream(buffer: str) -> Tuple[List[str], str]:
    """Split a streaming buffer into complete lines and the remainder."""
    if "\n" not in buffer:
        return [], buffer
    parts = buffer.split("\n")
    return parts[:-1], parts[-1]


def parse_all(lines: Iterable[str]) -> List[Command]:
    commands = []
    for line in lines:
        cmd = parse_line(line)
        if cmd is not None:
            commands.append(cmd)
    return commands
