"""A local, text-only way to "see" the screen.

Skydive-class agents expect a vision model. If the model you have installed
is text-only (many small local models are), OpenSkydive falls back to macOS's
built-in Vision framework OCR: every piece of on-screen text is read with its
bounding box, converted to the same 0..1000 coordinates the planner already
uses, and given to the model as a compact listing. The frontmost app name is
included too.

Nothing leaves the machine. OCR runs on-device and takes roughly a second per
changed frame; results are cached by frame fingerprint.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class TextItem:
    text: str
    x: int  # centre, normalised 0..1000
    y: int
    confidence: float = 0.0


@dataclass
class EyesResult:
    items: List[TextItem]
    frontmost_app: str = ""
    elapsed_ms: int = 0

    def render(self, max_items: int = 120) -> str:
        lines = []
        if self.frontmost_app:
            lines.append(f"Frontmost app: {self.frontmost_app}")
        if not self.items:
            lines.append(
                "No readable text was recognised on screen. The screen may show "
                "only images, icons or unlabelled controls. You can still use "
                "keyboard shortcuts, open_app, open_url, scroll, or click known "
                "coordinates."
            )
            return "\n".join(lines)
        lines.append(
            "Visible text recognised on screen (OCR); each entry is "
            "`\"label\" at (x, y)` where x,y (0..1000) is the CENTRE of the label:"
        )
        shown = self.items[:max_items]
        for item in shown:
            label = item.text.replace("\n", " ").strip()
            if len(label) > 80:
                label = label[:77] + "..."
            lines.append(f'- "{label}" at ({item.x}, {item.y})')
        if len(self.items) > max_items:
            lines.append(f"... and {len(self.items) - max_items} more text items not shown")
        return "\n".join(lines)


def vision_available() -> bool:
    try:
        import Vision  # noqa: F401
        from Quartz import CGImageSourceCreateWithURL  # noqa: F401
        return True
    except Exception:
        return False


def frontmost_app() -> str:
    try:
        from AppKit import NSWorkspace  # type: ignore
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return str(app.localizedName() or "")
    except Exception:
        return ""


def normalise_box(box) -> Tuple[int, int]:
    """Vision bounding box (origin bottom-left) -> centre in 0..1000 (top-left)."""
    cx = (box.origin.x + box.size.width / 2.0) * 1000.0
    cy = (1.0 - (box.origin.y + box.size.height / 2.0)) * 1000.0
    return (int(round(max(0.0, min(1000.0, cx)))), int(round(max(0.0, min(1000.0, cy)))))


def ocr_bytes(image: bytes, suffix: str = ".jpg") -> List[TextItem]:
    """Run on-device OCR on encoded image bytes."""
    from Quartz import CGImageSourceCreateWithURL, CGImageSourceCreateImageAtIndex  # type: ignore
    from Vision import (  # type: ignore
        VNRecognizeTextRequest,
        VNImageRequestHandler,
        VNRequestTextRecognitionLevelAccurate,
    )
    from Foundation import NSURL  # type: ignore

    fd, path = tempfile.mkstemp(suffix=suffix, prefix="openskydive-ocr-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(image)
        url = NSURL.fileURLWithPath_(path)
        src = CGImageSourceCreateWithURL(url, None)
        cg = CGImageSourceCreateImageAtIndex(src, 0, None)
        if cg is None:
            return []
        req = VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(True)
        handler = VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
        handler.performRequests_error_([req], None)
        items: List[TextItem] = []
        for obs in req.results() or []:
            candidates = obs.topCandidates_(1)
            if not candidates:
                continue
            cand = candidates[0]
            text = str(cand.string()).strip()
            if not text:
                continue
            x, y = normalise_box(obs.boundingBox())
            items.append(TextItem(text=text, x=x, y=y, confidence=float(cand.confidence())))
        # Reading order: top-to-bottom (with a small row tolerance), left-to-right.
        items.sort(key=lambda it: (it.y // 25, it.x))
        return items
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def format_eyes_result(items: List[TextItem], app: str = "", elapsed_ms: int = 0) -> EyesResult:
    return EyesResult(items=list(items), frontmost_app=app, elapsed_ms=elapsed_ms)


class TextEyes:
    """Caches OCR per frame fingerprint and reports the frontmost app."""

    def __init__(self) -> None:
        self._cache: dict = {}
        self.last_result: Optional[EyesResult] = None
        self.looks = 0

    def look(self, frame) -> EyesResult:
        import time

        cached = self._cache.get(frame.fingerprint)
        if cached is not None:
            app = frontmost_app()
            self.last_result = EyesResult(cached.items, app, 0)
            return self.last_result
        t0 = time.time()
        items = ocr_bytes(frame.image)
        elapsed = int((time.time() - t0) * 1000)
        self.looks += 1
        result = EyesResult(items=items, frontmost_app=frontmost_app(), elapsed_ms=elapsed)
        # Keep a tiny cache: last 4 distinct frames is plenty.
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[frame.fingerprint] = result
        self.last_result = result
        return result
