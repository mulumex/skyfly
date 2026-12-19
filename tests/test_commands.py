import pytest

from openskydive.commands import CommandError, parse_all, parse_line, split_stream


def test_parse_click_defaults():
    cmd = parse_line("click 512 318")
    assert cmd.kind == "click"
    assert cmd.args == (512, 318, "left", 1)


def test_parse_click_button_and_count():
    cmd = parse_line("click 10 20 right 2")
    assert cmd.args == (10, 20, "right", 2)


@pytest.mark.parametrize("line", [
    "I should click the button now",
    "Let me think about this...",
    "```",
    "",
    "   ",
    "- a bullet that is prose",
])
def test_prose_lines_ignored(line):
    assert parse_line(line) is None


def test_bulleted_command_parsed():
    cmd = parse_line("- click 100 200")
    assert cmd.kind == "click" and cmd.args[:2] == (100, 200)


def test_malformed_known_verb_raises():
    with pytest.raises(CommandError):
        parse_line("click nowhere fast")


def test_out_of_range_coordinate_raises():
    with pytest.raises(CommandError):
        parse_line("click 1001 5")


def test_type_quoted():
    cmd = parse_line('type "hello \\"world\\""')
    assert cmd.kind == "type"
    assert cmd.args[0] == 'hello "world"'


def test_type_unquoted_raises():
    with pytest.raises(CommandError):
        parse_line("type hello")


def test_key_chord():
    assert parse_line("key cmd+t").args[0] == "cmd+t"
    assert parse_line("key enter").args[0] == "enter"


@pytest.mark.parametrize("line", ["key meta+t", "key hyper+x", "key"])
def test_key_invalid(line):
    with pytest.raises(CommandError):
        parse_line(line)


def test_scroll():
    assert parse_line("scroll down").args == ("down", 3)
    assert parse_line("scroll up 5").args == ("up", 5)
    with pytest.raises(CommandError):
        parse_line("scroll sideways")


def test_drag_and_move():
    assert parse_line("drag 1 2 3 4").args == (1, 2, 3, 4)
    assert parse_line("move 9 9").args == (9, 9)


def test_wait_units():
    assert parse_line("wait 500ms").args == (500,)
    assert parse_line("wait 2s").args == (2000,)
    with pytest.raises(CommandError):
        parse_line("wait forever")


def test_open_url_requires_http():
    assert parse_line("open_url https://example.com/x").kind == "open_url"
    with pytest.raises(CommandError):
        parse_line("open_url file:///etc/passwd")


def test_open_app():
    assert parse_line("open_app Safari").args == ("Safari",)


def test_point_box_arrow():
    assert parse_line('point 10 20 "here"').args == (10, 20, "here")
    assert parse_line('box 1 2 3 4 "label"').args == (1, 2, 3, 4, "label")
    assert parse_line("arrow 1 2 3 4").args == (1, 2, 3, 4)


def test_done_fail_say():
    assert parse_line('done "all good"').args == ("all good",)
    assert parse_line('fail "nope"').args == ("nope",)
    assert parse_line('say "hi there"').args == ("hi there",)


def test_split_stream():
    lines, rest = split_stream("click 1 2\ntyp")
    assert lines == ["click 1 2"] and rest == "typ"
    lines, rest = split_stream("no-newline")
    assert lines == [] and rest == "no-newline"


def test_parse_all_skips_prose():
    cmds = parse_all(["hello", "click 1 2", "", "done \"x\""])
    assert [c.kind for c in cmds] == ["click", "done"]


def test_describe():
    long_text = "a very long piece of text that goes on and on and on and on and on and on"
    cmd = parse_line(f'type "{long_text}"')
    assert '..."' in cmd.describe()
