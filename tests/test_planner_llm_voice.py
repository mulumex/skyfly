import json

from openskydive.capture import SyntheticCapture
from openskydive.frames import FrameBuffer
from openskydive.llm import ChatClient, LLMConfig, ScriptedClient
from openskydive import planner
from openskydive.voice import instant_command


def _frame():
    return SyntheticCapture().capture()


def test_build_messages_structure():
    msgs = planner.build_messages("do the thing", [_frame()], ["clicked X"])
    assert msgs[0]["role"] == "system"
    assert "click X Y" in msgs[0]["content"]
    user_text = msgs[1]["content"][0]["text"]
    assert "Goal: do the thing" in user_text
    assert "clicked X" in user_text
    assert msgs[1]["content"][1]["type"] == "image_url"


def test_build_messages_no_frames():
    msgs = planner.build_messages("g", [])
    assert "No frames" in msgs[1]["content"][0]["text"]
    assert len(msgs[1]["content"]) == 2  # text + instruction only


def test_build_messages_screen_note():
    msgs = planner.build_messages("g", [_frame()], screen_note="SCREEN UNCHANGED blah")
    assert "SCREEN UNCHANGED" in msgs[1]["content"][0]["text"]


def test_describe_frames_reports_ages():
    cap = SyntheticCapture()
    text = planner.describe_frames([cap.capture(), cap.capture()])
    assert "frame #1" in text and "frame #2" in text
    assert "Current frame is #2" in text


class _FakeResp:
    def __init__(self, lines):
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _sse(chunks):
    lines = []
    for chunk in chunks:
        payload = {"choices": [{"delta": {"content": chunk}}]}
        lines.append(("data: " + json.dumps(payload) + "\n").encode())
    lines.append(b"data: [DONE]\n")
    return _FakeResp(lines)


def test_chat_client_streams_complete_lines():
    seen = {}

    def opener(req, timeout=None):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data.decode())
        return _sse(['click 1', '00 200\ntype "hi', '"\ndone "ok"'])

    client = ChatClient(LLMConfig(base_url="http://x/v1", model="m", api_key="k"),
                        opener=opener)
    lines = list(client.stream_lines([{"role": "user", "content": "hi"}]))
    assert seen["url"] == "http://x/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["stream"] is True
    # Lines are only yielded once complete.
    assert lines[0] == "click 100 200"
    assert lines[1] == 'type "hi"'
    assert lines[2] == 'done "ok"'


def test_scripted_client_exhaustion_says_done():
    client = ScriptedClient(script=[])
    assert list(client.stream_lines([])) == ['done "script exhausted"']


def test_instant_commands():
    assert instant_command("scroll down").kind == "scroll"
    assert instant_command("open Safari").args == ("Safari",)
    assert instant_command("type hello world").args == ("hello world",)
    assert instant_command("copy").args == ("cmd+c",)
    assert instant_command("new tab").args == ("cmd+t",)
    assert instant_command("press enter").args == ("enter",)


def test_instant_command_misses_go_to_planner():
    assert instant_command("book a flight to Tokyo next Friday") is None
    assert instant_command("what time is it") is None
    assert instant_command("") is None


def test_frame_buffer_feeds_engine_shape():
    # Smoke: buffer + planner + scripted client compose.
    buf = FrameBuffer()
    cap = SyntheticCapture()
    for _ in range(2):
        buf.push(cap.capture())
    frames = buf.since(0)
    msgs = planner.build_messages("goal", frames)
    assert len(msgs[1]["content"]) == 1 + len(frames) + 1
