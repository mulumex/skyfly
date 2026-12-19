"""Voice input (record + on-device transcription) and spoken output.

Everything here is optional and degrades gracefully:

- Microphone capture uses AVFoundation's ``AVAudioRecorder`` (needs
  Microphone permission; macOS prompts on first use).
- Transcription uses Apple's Speech framework with on-device recognition
  (needs Speech Recognition permission), so audio never leaves the machine.
- Spoken replies use the built-in ``say`` command. A ``Speaker`` runs a
  background queue with "latest wins": a new phrase interrupts the current one,
  and ``stop()`` silences it immediately.

The heavy macOS frameworks are imported lazily so the rest of the package
(and the test suite) works without them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Callable, Optional


class VoiceIOError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------

def _pump(seconds: float = 0.05) -> None:
    try:
        import CoreFoundation  # type: ignore

        CoreFoundation.CFRunLoopRunInMode(CoreFoundation.kCFRunLoopDefaultMode, seconds, False)
    except Exception:
        time.sleep(seconds)


def _request_permission(status_fn, request_fn, label: str, timeout: float = 45.0) -> bool:
    """Wait for a TCC permission, triggering the prompt if undetermined.

    Returns True only when granted. Status codes: 0 not determined, 1
    restricted, 2 denied, 3 authorized.
    """
    status = status_fn()
    if status == 3:
        return True
    if status in (1, 2):
        return False
    try:
        request_fn()
    except Exception as exc:
        raise VoiceIOError(f"could not request {label} permission: {exc}") from exc
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = status_fn()
        if status == 3:
            return True
        if status in (1, 2):
            return False
        _pump(0.08)
    return status_fn() == 3


def mic_status() -> Optional[int]:
    try:
        import AVFoundation  # type: ignore

        return int(AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(
            AVFoundation.AVMediaTypeAudio))
    except Exception:
        return None


def request_mic_access(timeout: float = 45.0) -> bool:
    """Ensure Microphone permission. Shows the macOS prompt once if needed."""
    try:
        import AVFoundation  # type: ignore
    except Exception as exc:
        raise VoiceIOError("AVFoundation unavailable (pip install pyobjc-framework-AVFoundation)") from exc

    def _request():
        AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVFoundation.AVMediaTypeAudio, lambda _ok: None)

    return _request_permission(mic_status, _request, "Microphone", timeout)


def speech_status() -> Optional[int]:
    try:
        import Speech  # type: ignore

        return int(Speech.SFSpeechRecognizer.authorizationStatus())
    except Exception:
        return None


def request_speech_access(timeout: float = 30.0) -> bool:
    """Ensure Speech Recognition permission. Shows the macOS prompt once if needed."""
    try:
        import Speech  # type: ignore
    except Exception as exc:
        raise VoiceIOError("Speech framework unavailable (pip install pyobjc-framework-Speech)") from exc

    def _request():
        Speech.SFSpeechRecognizer.requestAuthorization_(lambda _st: None)

    return _request_permission(speech_status, _request, "Speech Recognition", timeout)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

class MicRecorder:
    """Records mono 16 kHz 16-bit PCM WAV with AVAudioRecorder."""

    def __init__(self) -> None:
        self._recorder = None
        self._path: Optional[str] = None
        self.started_at: float = 0.0

    @property
    def recording(self) -> bool:
        return self._recorder is not None and bool(self._recorder.isRecording())

    @property
    def elapsed(self) -> float:
        return (time.time() - self.started_at) if self.started_at else 0.0

    def start(self) -> None:
        if self.recording:
            return
        import AVFoundation  # type: ignore
        from Foundation import NSURL  # type: ignore

        fd, path = tempfile.mkstemp(suffix=".wav", prefix="openskydive-mic-")
        os.close(fd)
        url = NSURL.fileURLWithPath_(path)
        settings = {
            AVFoundation.AVFormatIDKey: AVFoundation.kAudioFormatLinearPCM,
            AVFoundation.AVSampleRateKey: 16000.0,
            AVFoundation.AVNumberOfChannelsKey: 1,
            AVFoundation.AVLinearPCMBitDepthKey: 16,
            AVFoundation.AVLinearPCMIsFloatKey: False,
            AVFoundation.AVLinearPCMIsBigEndianKey: False,
        }
        recorder, err = AVFoundation.AVAudioRecorder.alloc().initWithURL_settings_error_(
            url, settings, None)
        if recorder is None:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise VoiceIOError(f"could not create audio recorder: {err}")
        if not recorder.prepareToRecord() or not recorder.record():
            try:
                os.unlink(path)
            except OSError:
                pass
            raise VoiceIOError("microphone recording could not start")
        self._recorder = recorder
        self._path = path
        self.started_at = time.time()

    def stop(self) -> Optional[str]:
        """Stop and return the WAV path (or None if nothing was recorded)."""
        recorder, path = self._recorder, self._path
        self._recorder, self._path, self.started_at = None, None, 0.0
        if recorder is not None:
            try:
                recorder.stop()
            except Exception:
                pass
        if path and os.path.exists(path) and os.path.getsize(path) > 1000:
            return path
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
        return None


def delete_file(path: Optional[str]) -> None:
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Transcription (on-device)
# ---------------------------------------------------------------------------

def transcribe_file(
    path: str,
    on_partial: Optional[Callable[[str], None]] = None,
    timeout: float = 25.0,
    locale: str = "en-US",
) -> str:
    """Transcribe a WAV using Apple's on-device Speech recognizer.

    Calls ``on_partial(text)`` as partial results arrive. Raises VoiceIOError
    if the Speech framework is unavailable or not authorized.
    """
    try:
        import Speech  # type: ignore
        import Foundation  # type: ignore
    except Exception as exc:
        raise VoiceIOError(
            "Speech framework unavailable (pip install pyobjc-framework-Speech)") from exc
    if speech_status() != 3:
        raise VoiceIOError(
            "Speech Recognition permission is not granted (System Settings > "
            "Privacy & Security > Speech Recognition)")

    recognizer = Speech.SFSpeechRecognizer.alloc().initWithLocale_(
        Foundation.NSLocale.localeWithLocaleIdentifier_(locale))
    if recognizer is None or not recognizer.isAvailable():
        raise VoiceIOError("speech recognizer is not available right now")
    url = Foundation.NSURL.fileURLWithPath_(path)
    request = Speech.SFSpeechURLRecognitionRequest.alloc().initWithURL_(url)
    try:
        if recognizer.supportsOnDeviceRecognition():
            request.setRequiresOnDeviceRecognition_(True)
    except Exception:
        pass
    request.setShouldReportPartialResults_(True)

    state = {"text": "", "done": False, "error": None, "last_partial": ""}
    done = threading.Event()

    def handler(result, error):
        if error is not None:
            state["error"] = str(error)
            state["done"] = True
            done.set()
            return
        if result is None:
            return
        try:
            text = str(result.bestTranscription().formattedString()).strip()
        except Exception:
            return
        if result.isFinal():
            state["text"] = text
            state["done"] = True
            done.set()
        elif text and text != state["last_partial"]:
            state["last_partial"] = text
            if on_partial is not None:
                try:
                    on_partial(text)
                except Exception:
                    pass

    recognizer.recognitionTaskWithRequest_resultHandler_(request, handler)
    deadline = time.time() + timeout
    while not state["done"] and time.time() < deadline:
        _pump(0.08)
    if state["error"]:
        raise VoiceIOError(f"transcription failed: {state['error']}")
    if not state["done"]:
        raise VoiceIOError("transcription timed out")
    return state["text"]


# ---------------------------------------------------------------------------
# Spoken output
# ---------------------------------------------------------------------------

class _SynthProc:
    """Process-like handle around in-process NSSpeechSynthesizer speech.

    Speaking inside our own process (instead of spawning ``say``) keeps the
    pill window on screen: a child voice process would deactivate a
    background-launched accessory app and macOS would hide its window.
    """

    def __init__(self, synth, text: str) -> None:
        self.synth = synth
        self.text = text
        self.done = False
        self._pump = None
        try:
            import CoreFoundation  # type: ignore

            self._pump = CoreFoundation.CFRunLoopRunInMode
            self._mode = CoreFoundation.kCFRunLoopDefaultMode
        except Exception:
            self._pump = None

    def poll(self):
        if self.done:
            return 0
        try:
            return None if self.synth.isSpeaking() else 0
        except Exception:
            return 0

    def wait(self, timeout=None):
        deadline = time.time() + (timeout or 120)
        while time.time() < deadline and not self.done:
            try:
                if not self.synth.isSpeaking():
                    self.done = True
                    return 0
            except Exception:
                self.done = True
                return 0
            if self._pump is not None:
                try:
                    # Pumping this thread's run loop lets synthesis progress.
                    self._pump(self._mode, 0.05, False)
                except Exception:
                    time.sleep(0.03)
            else:
                time.sleep(0.03)
        self.done = True
        try:
            self.synth.stopSpeaking()
        except Exception:
            pass
        return 0

    def terminate(self):
        self.done = True
        try:
            self.synth.stopSpeaking()
        except Exception:
            pass

    kill = terminate


def _default_say_runner(rate: int):
    """Speak with in-process NSSpeechSynthesizer; fall back to the ``say`` CLI."""
    try:
        from AppKit import NSSpeechSynthesizer  # type: ignore

        synth = NSSpeechSynthesizer.alloc().initWithVoice_(None)
        if synth is not None:
            try:
                synth.setRate_(float(rate))
            except Exception:
                pass

            def run_synth(text: str):
                if synth.isSpeaking():
                    synth.stopSpeaking()
                if not synth.startSpeakingString_(text):
                    return None
                return _SynthProc(synth, text)

            return run_synth
    except Exception:
        pass

    say = shutil.which("say")

    def run_cli(text: str):
        if not say:
            return None
        try:
            return subprocess.Popen(
                [say, "-r", str(rate), text],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return None

    return run_cli


def _tts_available(runner) -> bool:
    if runner is not None:
        return True
    if shutil.which("say"):
        return True
    try:
        import AppKit  # noqa: F401

        return True
    except Exception:
        return False


class Speaker:
    """Speaks phrases aloud; the newest phrase interrupts the current one."""

    def __init__(self, enabled: bool = True, rate: int = 190, runner=None) -> None:
        self.enabled = enabled and _tts_available(runner)
        self.rate = rate
        self._runner = runner or _default_say_runner(rate)
        self._cond = threading.Condition()
        self._pending: Optional[str] = None
        self._proc = None
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self.spoken: list = []  # history, handy for tests/debug

    def _ensure_thread(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="openskydive-speaker")
            self._thread.start()

    def say(self, text: str) -> None:
        text = " ".join(str(text).split()).strip()
        if not text or not self.enabled:
            return
        self._ensure_thread()
        with self._cond:
            self._pending = text
            self.spoken.append(text)
            self._cond.notify()
        self._interrupt_current()

    def _interrupt_current(self) -> None:
        with self._cond:
            proc = self._proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass

    def stop(self) -> None:
        with self._cond:
            self._pending = None
        self._interrupt_current()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify_all()
        self._interrupt_current()

    @property
    def speaking(self) -> bool:
        with self._cond:
            proc = self._proc
        try:
            return proc is not None and proc.poll() is None
        except Exception:
            return False

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait(0.5)
                if self._closed:
                    return
                text = self._pending
                self._pending = None
            try:
                proc = self._runner(text)
            except Exception:
                continue
            if proc is None:
                continue
            with self._cond:
                self._proc = proc
            try:
                proc.wait(timeout=120)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            with self._cond:
                if self._proc is proc:
                    self._proc = None
