"""Deterministic safety gate in front of every action.

Like the projects that came before us (Freefall, Canopy, OpenSkydive), we do
not ask the model to judge its own risk — a plain substring classifier runs
first, and anything sensitive waits for a human. The gate never calls a model
and never touches the screen; it only classifies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .commands import Command


class Risk(Enum):
    SAFE = "safe"
    SENSITIVE = "sensitive"
    DANGEROUS = "dangerous"


class Mode(Enum):
    DRY_RUN = "dry-run"        # plan and print, touch nothing
    REVIEW = "review"          # safe runs, sensitive/dangerous wait for approval
    AUTO = "auto"              # everything runs (still gated by user override)
    GUIDE = "guide"            # explain/annotate only, never acts


@dataclass(frozen=True)
class Verdict:
    risk: Risk
    reason: str

    @property
    def needs_approval(self) -> bool:
        return self.risk is not Risk.SAFE


# Words that, when typed, usually mean something irreversible is about to happen.
_SENSITIVE_WORDS = (
    "delete ", "delete\n", "remove all", "erase", "overwrite",
    "send ", "pay ", "purchase", "buy now", "checkout",
    "password", "credential", "api key", "secret",
    "rm -rf", "format", "sudo ", "chmod", "purge",
)

_DANGEROUS_WORDS = (
    "rm -rf", "mkfs", "dd if=", "shutdown", "reboot",
    "killall", "diskutil erase", "wipe",
)

_SENSITIVE_KEYS = {"enter", "return"}
_DANGEROUS_CHORDS = {"cmd+q", "cmd+delete", "alt+f4", "ctrl+alt+delete"}


def classify(cmd: Command) -> Verdict:
    if cmd.kind == "type":
        text = cmd.args[0].lower()
        for word in _DANGEROUS_WORDS:
            if word in text:
                return Verdict(Risk.DANGEROUS, f"typed text contains {word.strip()!r}")
        for word in _SENSITIVE_WORDS:
            if word in text:
                return Verdict(Risk.SENSITIVE, f"typed text contains {word.strip()!r}")
        return Verdict(Risk.SAFE, "plain typing")

    if cmd.kind == "key":
        chord = cmd.args[0].lower()
        if chord in _DANGEROUS_CHORDS:
            return Verdict(Risk.DANGEROUS, f"{chord} can destroy work or sessions")
        key = chord.split("+")[-1]
        if key in _SENSITIVE_KEYS and "+" in chord:
            return Verdict(Risk.SENSITIVE, "modified Enter can submit a form")
        if key in _SENSITIVE_KEYS:
            return Verdict(Risk.SENSITIVE, "Enter can submit/send")
        return Verdict(Risk.SAFE, "key chord")

    if cmd.kind == "open_url":
        host = cmd.args[0]
        if any(t in host for t in ("bank", "pay", "checkout", "login", "signin")):
            return Verdict(Risk.SENSITIVE, "URL looks like a payment/login page")
        return Verdict(Risk.SAFE, "open URL")

    if cmd.kind in ("click", "double_click", "drag"):
        return Verdict(Risk.SAFE, "pointer action (user can interrupt)")

    return Verdict(Risk.SAFE, "no risk")


# Commands that actually change the screen (as opposed to annotate/reply).
ACTING_KINDS = {
    "click", "double_click", "drag", "type", "key", "scroll",
    "move", "open_app", "open_url", "wait",
}
ANNOTATING_KINDS = {"point", "box", "arrow", "clear_overlay", "say"}
TERMINAL_KINDS = {"done", "fail"}


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    needs_approval: bool = False
    verdict: Verdict | None = None


def gate(cmd: Command, mode: Mode, approver=None) -> Decision:
    """Decide whether ``cmd`` may run under ``mode``.

    ``approver`` is an optional callable ``(cmd, verdict) -> bool`` used in
    REVIEW mode. Without one, sensitive actions are denied (fail closed).
    """
    verdict = classify(cmd)

    if cmd.kind in TERMINAL_KINDS:
        return Decision(True, "terminal command", verdict=verdict)

    if mode is Mode.GUIDE and cmd.kind in ACTING_KINDS:
        return Decision(False, "guide mode never acts", verdict=verdict)

    if mode is Mode.DRY_RUN:
        return Decision(False, "dry-run: planned, not executed", verdict=verdict)

    if mode is Mode.AUTO:
        return Decision(True, "auto mode", verdict=verdict)

    # REVIEW
    if not verdict.needs_approval:
        return Decision(True, "safe", verdict=verdict)
    if approver is None:
        return Decision(False, f"needs approval ({verdict.reason}); no approver configured",
                        needs_approval=True, verdict=verdict)
    ok = bool(approver(cmd, verdict))
    return Decision(ok, "approved by user" if ok else "denied by user",
                    needs_approval=True, verdict=verdict)
