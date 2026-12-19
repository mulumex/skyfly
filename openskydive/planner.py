"""Prompt building for the planner model.

The model sees: the goal, the newest frames of the live feed (with how long
ago each was captured), a short history of what already happened, and whether
the screen changed since its last action. It answers with one command per
line, which the engine executes as each line completes.
"""

from __future__ import annotations

import io
from typing import Iterable, List, Optional

from .frames import Frame, relative_times
from .llm import image_part, text_part

# Small cache of grid-annotated frames keyed by raw frame fingerprint.
_GRID_CACHE: dict = {}
_GRID_CACHE_MAX = 8


def annotate_for_model(frame: Frame) -> Frame:
    """Draw a faint 0..1000 coordinate grid + labels onto a copy of the frame.

    Visual anchors make vision models far better at turning a target they can
    see into normalized coordinates. Falls back to the raw frame when Pillow
    is unavailable. Cached by frame fingerprint so unchanged frames are cheap.
    """
    cached = _GRID_CACHE.get(frame.fingerprint)
    if cached is not None:
        return cached
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception:
        return frame
    try:
        img = Image.open(io.BytesIO(frame.image)).convert("RGB")
        w, h = img.size
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for i in range(1, 10):
            x = int(round(w * i / 10.0))
            y = int(round(h * i / 10.0))
            draw.line([(x, 0), (x, h)], fill=(255, 255, 255, 44), width=1)
            draw.line([(0, y), (w, y)], fill=(255, 255, 255, 44), width=1)
        draw.rectangle([0, 0, w - 1, h - 1], outline=(255, 255, 255, 95), width=2)
        font = None
        for path in ("/System/Library/Fonts/Helvetica.ttc",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(path, 15)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()
        for v in (200, 400, 600, 800):
            x = int(round(w * v / 1000.0))
            y = int(round(h * v / 1000.0))
            for (tx, ty) in ((x + 4, 4), (4, y + 4)):
                label = str(v)
                try:
                    bbox = draw.textbbox((tx, ty), label, font=font)
                except Exception:
                    bbox = (tx, ty, tx + 30, ty + 14)
                draw.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2],
                               fill=(0, 0, 0, 170))
                draw.text((tx, ty), label, fill=(255, 255, 255, 240), font=font)
        merged = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        out = io.BytesIO()
        merged.save(out, format="JPEG", quality=86)
        annotated = Frame(
            index=frame.index,
            image=out.getvalue(),
            mime="image/jpeg",
            width=w,
            height=h,
            captured_at=frame.captured_at,
            captured_mono=frame.captured_mono,
            fingerprint=frame.fingerprint + "-grid",
        )
        if len(_GRID_CACHE) >= _GRID_CACHE_MAX:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        _GRID_CACHE[frame.fingerprint] = annotated
        return annotated
    except Exception:
        return frame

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

Coordinate grid:
- Every frame has a faint 10x10 reference grid drawn on it. The vertical lines are x=100, 200, ..., 900 and the horizontal lines are y=100, 200, ..., 900. Labels 200, 400, 600, 800 appear along the top edge (x) and the left edge (y).
- Coordinates are 0..1000 across the whole image: (0, 0) is the top-left corner, (1000, 1000) the bottom-right. The right edge of the image is x=1000 and the bottom edge is y=1000.

Rules:
- One command per line. Bare prose lines are ignored.
- Before clicking, locate the target using the grid: find the grid cell that contains it, then estimate the centre of the label, button or icon inside that cell. Click the centre, not an edge.
- Double-check that the target really is what the goal asks for: read its visible label first. If you cannot see the target, scroll, use a keyboard shortcut, or open the app by name instead of guessing a coordinate.
- Act in small steps and verify from the next frame after each action (the engine gives you a fresh screen every round). If you clicked or opened the wrong thing, undo/close it and correct your course before continuing.
- If a previous action produced SCREEN UNCHANGED, it did nothing: try a different spot or method instead of repeating it.
- Stop with `done` as soon as the goal is visibly complete, and make the summary say what you actually did (e.g. "Opened Safari and searched for red pandas"). Use `fail` if it is impossible.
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
        "Screen frames, oldest first (the last one is the current screen); each has a "
        "faint 0..1000 coordinate grid with 200/400/600/800 labels along the top and left edges:\n"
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
    # Attach every frame with a coordinate grid, newest last. Detail stays
    # "auto" so providers can trade cost for precision themselves.
    for frame in frames:
        annotated = annotate_for_model(frame)
        content.append(image_part(annotated.image, annotated.mime))
    content.append(text_part(
        "Reply with commands only, one per line. "
        "Start with `done` if the goal is already complete."
    ))

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
