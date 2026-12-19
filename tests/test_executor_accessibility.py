from openskydive.commands import parse_line
from openskydive.executor import Executor, NullBackend
from openskydive.narration import humanize


def test_cgevent_commands_fail_honestly_without_accessibility():
    backend = NullBackend()
    ex = Executor(backend, accessibility_check=lambda: False)
    for line in ("click 10 20", 'type "hi"', "key cmd+t", "scroll down 2"):
        result = ex.execute(parse_line(line))
        assert result.performed is False
        assert "Accessibility permission not granted" in result.detail
    assert backend.calls == []  # nothing was posted


def test_open_app_and_url_work_without_accessibility():
    backend = NullBackend()
    ex = Executor(backend, accessibility_check=lambda: False)
    assert ex.execute(parse_line("open_app Safari")).performed is True
    assert ex.execute(parse_line("open_url https://example.com")).performed is True
    assert ("open_app", "Safari") in backend.calls
    assert ("open_url", "https://example.com") in backend.calls


def test_commands_run_when_accessibility_granted():
    backend = NullBackend()
    ex = Executor(backend, accessibility_check=lambda: True)
    assert ex.execute(parse_line("click 10 20")).performed is True
    assert backend.calls and backend.calls[0][0] == "click"


def test_narration_explains_accessibility_failure():
    phrase = humanize(
        "  ▶ click 500 400 (left) -> Accessibility permission not granted — macOS ignores "
        "synthetic clicks and key presses until it is enabled in System Settings")
    assert "Accessibility permission is off" in phrase
    assert "click or type" in phrase
