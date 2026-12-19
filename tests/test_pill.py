import threading
import time

from openskydive.narration import humanize, mode_cycle, should_speak, visible_in_log
from openskydive.speech_io import Speaker


def test_humanize_goal_and_click():
    assert humanize("goal: scroll down the page (mode=review)") == "Working on: scroll down the page"
    assert humanize("  ▶ click 500 400 (left) -> clicked (500, 400) left x1") == "Clicking at 500, 400"
    assert humanize("  ▶ click 10 20 right -> clicked (10, 20) right x1") == "Right-clicking at 10, 20"
    assert humanize("  ▶ double_click 10 20 -> double-clicked (10, 20)") == "Double-clicking at 10, 20"


def test_humanize_type_key_scroll_open():
    assert humanize('  ▶ type "hello world" -> typed 11 chars') == "Typing 'hello world'"
    assert humanize("  ▶ key cmd+t -> pressed cmd+t") == "Pressing cmd t"
    assert humanize("  ▶ scroll down 3 -> scrolled down x3") == "Scrolling down"
    assert humanize("  ▶ open_app Safari -> opened Safari") == "Opening Safari"
    assert humanize("  ▶ open_url https://example.com -> opened https://example.com") == \
        "Opening https://example.com"


def test_humanize_annotations():
    assert humanize("  ✎ say 'all done now'") == "all done now"
    assert humanize("  ✎ point 250 250 'the button'") == "Pointing at the button"
    assert humanize("  ✎ box 1 2 3 4 'dialog'") == "Showing a box around dialog"
    assert humanize("  ✎ arrow 1 2 3 4") == "Drawing an arrow"
    assert humanize("  ✎ clear_overlay") == "Clearing the drawing"


def test_humanize_blocked_and_terminal():
    assert "Dry run" in humanize(
        "  ✗ blocked click 500 500 (left): dry-run: planned, not executed")
    assert "Skipped for safety" in humanize(
        '  ✗ blocked type "please delete all files": needs approval (typed text contains \'delete\'); no approver configured')
    assert humanize("done: opened Safari and searched") == "opened Safari and searched"
    assert humanize("fail: no such button") == "I couldn't do that: no such button"
    assert humanize("  ⏸ interrupted by user — re-observing") == \
        "You interrupted me — looking again."
    assert humanize("stop requested by user") == "Stopping."


def test_humanize_silent_events():
    assert humanize("[round 1] frame #1, OCR 101 text items (822 ms)") is None
    assert humanize("  ▶ wait 500ms -> waited 500ms") is None
    assert humanize("  ! rejected malformed command: bad") is None
    assert humanize("") is None


def test_visible_in_log():
    assert visible_in_log("goal: x") is True
    assert visible_in_log("  ▶ click 1 2 -> ok") is True
    assert visible_in_log("[round 2] frame #3") is False
    assert visible_in_log("  ! rejected") is False


def test_should_speak_only_final_outcome_or_blocked_permission():
    # quiet while working
    assert should_speak("goal: open safari (mode=review)") is False
    assert should_speak("  ▶ click 500 400 (left) -> clicked (500, 400) left x1") is False
    assert should_speak("  ▶ open_app Safari -> opened Safari") is False
    assert should_speak("  ✎ say 'hello'") is False
    assert should_speak("  ⏸ interrupted by user — re-observing") is False
    assert should_speak("  ✗ blocked click 1 2 (left): dry-run: planned, not executed") is False
    # final outcome is spoken
    assert should_speak("done: Opened Safari and searched for cats") is True
    assert should_speak("fail: no such application") is True
    # safety skip in a live mode and permission failures are spoken
    assert should_speak('  ✗ blocked type "send it": needs approval (x); no approver configured') is True
    assert should_speak("  ▶ click 1 2 (left) -> Accessibility permission not granted — x") is True


def test_mode_cycle():
    assert mode_cycle("dry-run") == "review"
    assert mode_cycle("review") == "auto"
    assert mode_cycle("auto") == "guide"
    assert mode_cycle("guide") == "dry-run"
    assert mode_cycle("weird") == "dry-run"


class FakeProc:
    def __init__(self, text, log, block=False):
        self.text = text
        self.log = log
        self.terminated = threading.Event()
        self._block = block
        self._done = threading.Event()
        log.append(("start", text))

    def poll(self):
        return None if not self._done.is_set() else 0

    def wait(self, timeout=None):
        if self._block:
            self._done.wait(timeout or 5)
            return 0
        time.sleep(0.02)
        self._done.set()
        self.log.append(("done", self.text))
        return 0

    def terminate(self):
        self.terminated.set()
        self.log.append(("term", self.text))
        self._done.set()

    def kill(self):
        self.terminate()


def test_speaker_speaks_and_newest_interrupts_current():
    log = []
    started = threading.Event()
    release_first = threading.Event()

    def runner(text):
        if text == "first":
            started.set()
            return FakeProc(text, log, block=True)
        return FakeProc(text, log, block=False)

    sp = Speaker(enabled=True, runner=runner)
    try:
        sp.say("first")
        assert started.wait(2)
        time.sleep(0.05)
        sp.say("second")
        deadline = time.time() + 2
        while time.time() < deadline and not any(x == ("done", "second") for x in log):
            time.sleep(0.02)
        assert ("term", "first") in log        # interrupted by the new phrase
        assert ("done", "second") in log       # newest phrase completed
        assert sp.spoken == ["first", "second"]
    finally:
        sp.close()


def test_speaker_disabled_says_nothing():
    log = []
    sp = Speaker(enabled=False, runner=lambda t: FakeProc(t, log))
    sp.say("hello")
    time.sleep(0.1)
    assert log == [] and sp.spoken == []
    sp.close()


def test_speaker_stop_silences():
    log = []
    started = threading.Event()
    sp = Speaker(enabled=True, runner=lambda t: (started.set(), FakeProc(t, log, block=True))[1])
    try:
        sp.say("long sentence")
        assert started.wait(2)
        sp.stop()
        time.sleep(0.1)
        assert ("term", "long sentence") in log
    finally:
        sp.close()
