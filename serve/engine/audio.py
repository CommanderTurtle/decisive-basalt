"""One optional, lazy Qwen3-ASR worker per server. The chat engine only sees text."""
from __future__ import annotations

import importlib.util
import json
import queue
import subprocess
import sys
import threading
from contextlib import suppress
from pathlib import Path

from serve.engine import lifeline

AUDIO_BYTES = 25 * 1024 * 1024
TIMEOUT_S = 300
_LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic", "de": "German",
    "fr": "French", "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian",
    "ko": "Korean", "ru": "Russian", "th": "Thai", "vi": "Vietnamese", "ja": "Japanese",
    "tr": "Turkish", "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech", "fil": "Filipino",
    "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}


class AudioError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _language(value: str) -> str:
    if isinstance(value, str):
        key = value.strip().lower()
        if not key:
            return ""
        name = _LANGUAGES.get(key, key.capitalize())
        if name in _LANGUAGES.values():
            return name
    raise AudioError(400, "unsupported Qwen3-ASR language")


def _exchange(proc, data: bytes, language: str) -> str:
    result = queue.Queue()

    def request():
        try:
            proc.stdin.write(json.dumps([len(data), language]).encode() + b"\n")
            proc.stdin.write(data)
            proc.stdin.flush()
            result.put(proc.stdout.readline(65536))
        except (OSError, ValueError):
            result.put(b"")

    # Cover the write as well: a native model load can stall before it reads the first byte.
    threading.Thread(target=request, daemon=True).start()
    try:
        status, text = json.loads(result.get(timeout=TIMEOUT_S))
    except queue.Empty:
        raise AudioError(504, "speech recognition timed out") from None
    except (ValueError, TypeError):
        raise AudioError(503, "speech worker failed; check the audio model and dependencies") from None
    if status in (400, 413):
        raise AudioError(status, text)
    if status != 200 or not isinstance(text, str):
        raise AudioError(503, "invalid speech worker response")
    return text


class Audio:
    """Keep a single recognizer warm, with no queue of large uploads or model load for text requests."""

    model = "qwen3-asr"

    def __init__(self, source: Path):
        from serve.engine.modelfile import cache_root
        from tools.audio_pack import resolve_audio

        for module in ("sherpa_onnx", "soundfile"):
            if importlib.util.find_spec(module) is None:
                raise ValueError("install sherpa-onnx and soundfile in the server environment (docs/audio.md)")
        self.directory = resolve_audio(source.expanduser(), cache_root()).resolve()
        self._turn = threading.Lock()
        self._state = threading.Lock()
        self._proc = None
        self._closed = False

    def _start(self):
        with self._state:
            if self._closed:
                raise AudioError(503, "speech recognition is stopping")
            if self._proc is None or self._proc.poll() is not None:
                self._stop()
                try:
                    self._proc = lifeline.popen(
                        [sys.executable, "-m", "serve.engine.audio_worker", str(self.directory)],
                        cwd=str(Path(__file__).resolve().parents[2]), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    )
                except OSError:
                    raise AudioError(503, "could not start speech worker") from None
            return self._proc

    def _stop(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            proc.wait()
            with suppress(OSError):
                proc.stdin.close()
            proc.stdout.close()

    def close(self):
        with self._state:
            self._closed = True
            self._stop()

    def transcribe(self, data: bytes, *, language: str = "") -> str:
        if not data:
            raise AudioError(400, "empty audio file")
        if len(data) > AUDIO_BYTES:
            raise AudioError(413, "audio exceeds the request limit")
        language = _language(language)
        if not self._turn.acquire(blocking=False):
            raise AudioError(429, "speech recognizer busy; retry later")
        try:
            return _exchange(self._start(), data, language)
        except AudioError as e:
            if e.status >= 500:
                with self._state:
                    self._stop()
            raise
        finally:
            self._turn.release()
