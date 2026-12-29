"""Speech worker lifecycle, language controls and bounded waveform decoding."""
import importlib.util
import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve.engine import audio, audio_worker
from serve.engine.audio import Audio, AudioError


class Worker(unittest.TestCase):
    def setUp(self):
        with (patch("importlib.util.find_spec", return_value=True),
              patch("tools.audio_pack.resolve_audio", return_value=Path.cwd())):
            self.asr = Audio(Path("asr.basalt"))
        self.addCleanup(self.asr.close)

    @staticmethod
    def process(lines):
        return Mock(stdin=io.BytesIO(), stdout=io.BytesIO(lines), poll=Mock(return_value=None))

    def test_validate_before_launch(self):
        with patch.object(audio.lifeline, "popen") as launch, patch.object(audio, "AUDIO_BYTES", 3):
            for data, language, status in ((b"", "", 400), (b"wav", "fr\nprompt", 400), (b"long", "", 413)):
                with self.assertRaises(AudioError) as e:
                    self.asr.transcribe(data, language=language)
                self.assertEqual(e.exception.status, status)
            with self.asr._turn, self.assertRaises(AudioError) as e:
                self.asr.transcribe(b"wav")
            self.assertEqual(e.exception.status, 429)
            launch.assert_not_called()

    def test_client_errors_keep_worker_and_language_is_per_clip(self):
        proc = self.process(b'[400,"bad file"]\n[200,"bonsoir"]\n[200,"yes"]\n')
        with patch.object(audio.lifeline, "popen", return_value=proc) as launch:
            with self.assertRaisesRegex(AudioError, "bad file"):
                self.asr.transcribe(b"err")
            self.assertEqual(self.asr.transcribe(b"abc", language="fr"), "bonsoir")
            self.assertEqual(self.asr.transcribe(b"def"), "yes")
            self.assertEqual(proc.stdin.getvalue(), b'[3, ""]\nerr[3, "French"]\nabc[3, ""]\ndef')
            self.asr.close()
            with self.assertRaisesRegex(AudioError, "stopping"):
                self.asr.transcribe(b"abc")
            launch.assert_called_once()
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()

    def test_timeout_releases_the_worker(self):
        proc = self.process(b"")
        with patch.object(audio.lifeline, "popen", return_value=proc), patch.object(audio, "TIMEOUT_S", 0):
            with patch.object(audio.queue.Queue, "get", side_effect=audio.queue.Empty):
                with self.assertRaises(AudioError) as e:
                    self.asr.transcribe(b"abc")
            self.assertEqual(e.exception.status, 504)
            proc.kill.assert_called_once()
            self.assertIsNone(self.asr._proc)

    def test_dead_worker_replaced(self):
        first, second = self.process(b""), self.process(b'[200,"new"]\n')
        with patch.object(audio.lifeline, "popen", side_effect=[first, second]):
            with self.assertRaises(AudioError) as e:
                self.asr.transcribe(b"abc")
            self.assertEqual(e.exception.status, 503)
            first.wait.assert_called_once()
            self.assertEqual(self.asr.transcribe(b"def", language="English"), "new")


@unittest.skipUnless(importlib.util.find_spec("soundfile"), "requires optional audio dependencies")
class Decoding(unittest.TestCase):
    @staticmethod
    def recording(samples, rate=16000, fmt="WAV", subtype=None):
        import soundfile as sf
        output = io.BytesIO()
        sf.write(output, samples, rate, format=fmt, subtype=subtype)
        return output.getvalue()

    def test_stereo_mono_and_format(self):
        import numpy as np
        for fmt in ("WAV", "MP3", "FLAC", "OGG"):
            with self.subTest(fmt=fmt):
                rate, data = audio_worker.waveform(self.recording(np.tile([.25, -.25], (4800, 1)), 24000, fmt))
                self.assertEqual((rate, data.shape, data.dtype), (24000, (4800,), np.float32))
                self.assertLess(np.max(np.abs(data)), .01)

    def test_bad_clips(self):
        import numpy as np
        for data in (b"invalid", self.recording(np.ones(10)), self.recording(np.ones(4800), 4000),
                     self.recording(np.ones((4800, 3))), self.recording(np.ones(4800), fmt="AIFF"),
                     self.recording(np.full(4800, np.nan), subtype="FLOAT")):
            with self.assertRaises(AudioError) as e:
                audio_worker.waveform(data)
            self.assertEqual(e.exception.status, 400)
        with patch.object(audio_worker, "MAX_SECONDS", 1), self.assertRaises(AudioError) as e:
            audio_worker.waveform(self.recording(np.zeros(16001), fmt="FLAC"))
        self.assertEqual(e.exception.status, 413)
