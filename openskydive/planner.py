"""Prompt building for the planner model.

The model sees: the goal, the newest frames of the live feed (with how long
ago each was captured), a short history of what already happened, and whether
the screen changed since its last action. It answers with one command per
line, which the engine executes as each line completes.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from .frames import Frame, relative_times
from .llm import image_part, text_part

SYSTEM_PROMPT = """You control this computer. You see screen frames and act by writing ONE command per line. Each line runs the moment you finish it, while you are still writing the next one, so write useful commands first and explain afterwards (or not at all).

Commands (coordinates are 0..1000 on each axis, origin top-left):
  click X Y [left|right|middle] [count]
  double_click X Y
  move X Y
  drag X1 Y1 X2 Y2
  scroll up|down|left|right [amount]
  type "text to type"
  key [mod+...]KEY        e.g. key cmd+t, key enter, key ctrl+l
  wait 500ms               (or 2s)
  open_app Safari
  open_url https://example.com
  point X Y "label"        draw a ring at a spot (guide the user, do not act)
  box X Y W H "label"      draw a labelled box
  arrow X1 Y1 X2 Y2        draw an arrow
  clear_overlay
  say "short message to show the user"
  done "one-line summary of what was accomplished"
  fail "why the task cannot be completed"

Rules:
- One command per line. Bare prose lines are ignored.
- Coordinates refer to the frames in THIS message. Be precise about the centre of the target.
- Prefer completing the goal in as few commands as possible, but verify from the next frames that each step worked before moving on.
- If a previous action produced SCREEN UNCHANGED, it did nothing: try a different spot or method instead of repeating it.
- Stop with `done` as soon as the goal is visibly complete. Use `fail` if it is impossible.
- Never type passwords or credentials yourself; ask the user instead with `say`.
"""


def describe_frames(frames: List[Frame]) -> str:
    if not frames:
        return "No frames captured yet."
    lines = []
    for frame, ago in relative_times(frames):
        lines.append(
            f"- frame #{frame.index}: {frame.width}x{frame.height}, "
            f"captured {ago:.1f}s ago"
        )
    newest = frames[-1]
    return (
        "Screen frames, oldest first (the last one is the current screen):\n"
        + "\n".join(lines)
        + f"\nCurrent frame is #{newest.index}."
    )


TEXT_SYSTEM_PROMPT = """You control this computer. You cannot see pixels; instead you are given a live OCR listing of the text visible on screen, each entry as `"label" at (x, y)` where x,y (0..1000, origin top-left) is the centre of that text. The frontmost app is named too.

You act by writing ONE command per line. Each line runs the moment you finish it, while you are still writing the next one, so write useful commands first.

Commands (coordinates are 0..1000 on each axis, origin top-left):
  click X Y [left|right|middle] [count]
  double_click X Y
  move X Y
  drag X1 Y1 X2 Y2
  scroll up|down|left|right [amount]
  type "text to type"
  key [mod+...]KEY        e.g. key cmd+t, key enter, key ctrl+l, key cmd+space
  wait 500ms               (or 2s)
  open_app Safari
  open_url https://example.com
  point X Y "label"        draw a ring at a spot (guide the user, do not act)
  box X Y W H "label"      draw a labelled box
  arrow X1 Y1 X2 Y2        draw an arrow
  clear_overlay
  say "short message to show the user"
  done "one-line summary of what was accomplished"
  fail "why the task cannot be completed"

Rules:
- One command per line. Bare prose lines are ignored.
- To click something you can read, use the (x, y) given for that exact label.
- Only text is visible to you; unlabelled icons cannot be located. For those, prefer keyboard shortcuts, `open_app`, `open_url`, `scroll`, or typing into a field you can identify by its visible label.
- If a previous action produced SCREEN UNCHANGED, it did nothing: try a different spot or method instead of repeating it.
- Stop with `done` as soon as the goal is visibly complete. Use `fail` if it is impossible.
- Never type passwords or credentials yourself; ask the user instead with `say`.
"""


def build_text_messages(
    goal: str,
    screen_text: str,
    history: Iterable[str] = (),
    screen_note: Optional[str] = None,
) -> list:
    """Prompt for text-only models: OCR listing instead of image frames."""
    history = list(history)
    parts = [f"Goal: {goal}\n", "Current screen (OCR):\n" + screen_text]
    if history:
        parts.append(
            "\nWhat has happened so far:\n" + "\n".join(f"- {h}" for h in history[-20:])
        )
    if screen_note:
        parts.append(f"\n{screen_note}")
    parts.append(
        "\nReply with commands only, one per line. Start with `done` if the goal is already complete."
    )
    return [
        {"role": "system", "content": TEXT_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_messages(
    goal: str,
    frames: List[Frame],
    history: Iterable[str] = (),
    screen_note: Optional[str] = None,
) -> list:
    history = list(history)
    text_parts = [
        f"Goal: {goal}\n",
        describe_frames(frames),
    ]
    if history:
        text_parts.append(
            "\nWhat has happened so far:\n" + "\n".join(f"- {h}" for h in history[-20:])
        )
    if screen_note:
        text_parts.append(f"\n{screen_note}")

    content = [text_part("\n".join(text_parts))]
    # Attach every frame, newest last. Detail stays "auto" so providers can
    # trade cost for precision themselves.
    for frame in frames:
        content.append(image_part(frame.image, frame.mime))
    content.append(text_part(
        "Reply with commands only, one per line. "
        "Start with `done` if the goal is already complete."
    ))

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
