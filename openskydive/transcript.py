"""Session transcripts.

Skydive keeps a text record of prompts and actions (never the screen video
or audio). We do the same: a Markdown file of what was asked, what the model
did, and how it ended. Frames are never saved unless --trace is passed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Transcript:
    goal: str
    path: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    events: List[str] = field(default_factory=list)
    outcome: str = "running"

    def log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.events.append(f"- [{stamp}] {text}")

    def finish(self, outcome: str) -> None:
        self.outcome = outcome

    def render(self) -> str:
        lines = [
            f"# OpenSkydive session — {(self.outcome)}",
            "",
            f"**Goal:** {self.goal}",
            f"**Started:** {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.started_at))}",
            "",
            "## Events",
            "",
        ]
        lines.extend(self.events or ["- (no events)"])
        lines.append("")
        return "\n".join(lines)

    def save(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        name = time.strftime("session-%Y%m%d-%H%M%S.md")
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.render())
        self.path = path
        return path
