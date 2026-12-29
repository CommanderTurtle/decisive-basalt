"""Private CPU speech worker. Binary clips on stdin, one JSON response per clip on stdout."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from serve.engine.audio import AUDIO_BYTES, AudioError
from tools.audio_pack import audio_files

MAX_SECONDS = 60


def waveform(data: bytes):
    import numpy as np
    import soundfile as sf

    try:
        with sf.SoundFile(io.BytesIO(data)) as reader:
            if reader.format not in ("WAV", "WAVEX", "FLAC", "MP3", "OGG") or (
                    reader.format == "OGG" and reader.subtype != "VORBIS"):
                raise AudioError(400, "expected WAV, MP3, FLAC or Ogg Vorbis")
            rate = reader.samplerate
            if not 8000 <= rate <= 96000 or reader.channels not in (1, 2):
                raise AudioError(400, "expected mono or stereo audio at 8 to 96 kHz")
            limit = MAX_SECONDS * rate
            samples = reader.read(limit + 1, dtype="float32", always_2d=True)
            if reader.frames <= limit and len(samples) != reader.frames:
                raise AudioError(400, "truncated audio file")
    except (sf.SoundFileError, ValueError, OSError, OverflowError):
        raise AudioError(400, "invalid or unsupported audio file") from None
    if len(samples) > limit:
        raise AudioError(413, f"audio exceeds {MAX_SECONDS} seconds")
    if len(samples) < rate // 10 or not np.isfinite(samples).all():
        raise AudioError(400, "expected at least 100 ms of finite audio samples")
    np.clip(samples, -1, 1, out=samples)
    return rate, samples.mean(axis=1)


def recognize(recognizer, data: bytes, language: str) -> str:
    rate, samples = waveform(data)
    stream = recognizer.create_stream()
    if language:
        stream.set_option("language", language)
    stream.accept_waveform(rate, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def emit(status: int, text: str):
    print(json.dumps([status, text]), flush=True)


def main(directory: Path):
    import sherpa_onnx

    files = audio_files(directory)
    recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(files["frontend"]), encoder=str(files["encoder"]),
        decoder=str(files["decoder"]), tokenizer=str(files["tokenizer"]),
        num_threads=4, max_total_len=2048, max_new_tokens=768,
    )
    source = sys.stdin.buffer
    while header := source.readline(128):
        length, language = json.loads(header)
        if not 0 < length <= AUDIO_BYTES:
            return
        data = source.read(length)
        if len(data) != length:
            return
        try:
            emit(200, recognize(recognizer, data, language))
        except AudioError as e:
            emit(e.status, str(e))
        finally:
            del data


if __name__ == "__main__":
    main(Path(sys.argv[1]))
