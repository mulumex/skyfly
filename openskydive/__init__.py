"""OpenSkydive: an open-source, model-agnostic real-time computer-use agent.

Inspired by the *idea* behind OpenAI's Skydive (a continuous screen feed, a
model that acts while it is still thinking, and a user who can interrupt at
any time). This project shares no code with Skydive and does not talk to its
servers.

Layout:

- ``frames``     frame model, display geometry, changed-frame buffer
- ``capture``    macOS screen capture (screencapture + sips) and capture thread
- ``commands``   the one-command-per-line language the model writes
- ``safety``     deterministic risk classifier and the action gate
- ``executor``   mouse/keyboard execution and user-activity monitoring
- ``llm``        minimal OpenAI-compatible streaming client (stdlib only)
- ``planner``    prompt building and model-backed planners
- ``engine``     the observe -> plan -> act loop
- ``overlay``    on-screen annotations (rings, boxes, labels)
- ``voice``      optional speech-to-text and text-to-speech hooks
- ``transcript`` session transcripts
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
