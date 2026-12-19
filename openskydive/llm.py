"""Minimal OpenAI-compatible streaming client (stdlib only).

Any server that speaks the ChatGPT-style chat-completions API works:
OpenAI, OpenRouter, Ollama (``/v1``), LM Studio, vLLM, llama.cpp-server, or a
local gateway. No vendor SDKs — one thin HTTP client using urllib.

Design: the planner writes one command per line and we yield each line the
moment it completes, so the engine can act while the model is still writing.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Iterator, Iterable, Optional


@dataclass
class LLMConfig:
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 180.0
    # Merged into every chat-completions request body, e.g.
    # {"reasoning_budget": 0} for llama.cpp reasoning models so their thinking
    # stays in reasoning_content and never reaches the command parser.
    extra_body: dict = field(default_factory=dict)
    # Extra HTTP headers (User-Agent, x-opencode-session, ...) for providers
    # that ask clients to identify themselves.
    headers: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        base = os.environ.get("OPENSKYDIVE_BASE_URL", "https://api.openai.com/v1")
        model = os.environ.get("OPENSKYDIVE_MODEL", "gpt-4o")
        key = (
            os.environ.get("OPENSKYDIVE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        # Ollama/LM Studio need no key but accept a placeholder.
        if not key and ("11434" in base or "1234" in base or "localhost" in base):
            key = "local"
        return cls(base_url=base.rstrip("/"), model=model, api_key=key)

    def resolve_key(self) -> Optional[str]:
        if self.api_key:
            return self.api_key
        return (
            os.environ.get("OPENSKYDIVE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
        )


class LLMError(RuntimeError):
    pass


def image_url(data: bytes, mime: str = "image/jpeg") -> str:
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def image_part(data: bytes, mime: str = "image/jpeg", detail: str = "auto") -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": image_url(data, mime), "detail": detail},
    }


@dataclass
class ChatClient:
    config: LLMConfig
    # Injectable opener for tests: callable(Request, timeout) -> response
    opener: Optional[object] = None

    def _url(self) -> str:
        return self.config.base_url.rstrip("/") + "/chat/completions"

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        headers.update(self.config.headers or {})
        key = self.config.resolve_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def stream_lines(
        self, messages: list, stop: Optional[object] = None
    ) -> Iterator[str]:
        """Yield complete lines as the model writes them, then the tail."""
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }
        if self.config.extra_body:
            payload.update(self.config.extra_body)
        req = urllib.request.Request(
            self._url(),
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        opener = self.opener or urllib.request.urlopen
        try:
            resp = opener(req, timeout=self.config.timeout)  # type: ignore[operator]
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500] if hasattr(exc, "read") else ""
            raise LLMError(f"HTTP {exc.code} from {self._url()}: {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"could not reach model endpoint {self._url()}: {exc}") from exc

        buffer = ""
        with resp:
            for raw_line in resp:
                if stop is not None:
                    try:
                        stopped = stop()  # type: ignore[operator]
                    except Exception:
                        stopped = False
                    if stopped:
                        return
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    delta = ""
                    for choice in chunk.get("choices") or []:
                        message = choice.get("delta") or choice.get("message") or {}
                        delta += message.get("content") or ""
                    if delta:
                        buffer += delta
                        while "\n" in buffer:
                            complete, buffer = buffer.split("\n", 1)
                            yield complete
                else:
                    # Non-streaming JSON fallback (some local servers ignore stream=true).
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for choice in obj.get("choices") or []:
                        content = (choice.get("message") or {}).get("content") or ""
                        buffer += content
                    while "\n" in buffer:
                        complete, buffer = buffer.split("\n", 1)
                        yield complete
        if buffer.strip():
            yield buffer


@dataclass
class ScriptedClient:
    """A deterministic fake model for tests and the offline demo.

    ``script`` is a list of reply strings (one per model call). Each call
    yields its reply one line at a time, exactly like a real stream.
    Also usable as an ``opener``-compatible? No — it implements the planner
    interface used by the engine directly.
    """

    script: list = field(default_factory=list)
    calls: list = field(default_factory=list)

    def stream_lines(self, messages: list, stop=None) -> Iterator[str]:
        self.calls.append(messages)
        if not self.script:
            yield 'done "script exhausted"'
            return
        reply = self.script.pop(0)
        for line in reply.split("\n"):
            if stop is not None:
                try:
                    if stop():  # type: ignore[operator]
                        return
                except Exception:
                    pass
            yield line
