"""CPU coverage of the companion CLI and the serving cache, with no model or ONNX runtime."""
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_pack import audio_files, audio_members, resolve_audio  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402


def write_model(path):
    (path / "tokenizer").mkdir(parents=True)
    for name in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx", "decoder.int8.onnx.data",
                 "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json"):
        (path / name).write_bytes(name.encode())
    return path


class AudioPackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = write_model(self.root / "speech")
        self.out = self.root / "speech.basalt"
        self.cache = self.root / "cache"

    def pack(self, *options, success=True):
        args = [sys.executable, str(Path(__file__).with_name("convert.py")), "--audio", str(self.src),
                "--out", str(self.out), *options]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result.stderr

    def test_directory_and_cli(self):
        (self.src / "decoder.onnx").write_bytes(b"unused")
        (self.src / "secret.txt").write_bytes(b"unrelated")
        self.assertEqual(resolve_audio(self.src, self.cache), self.src)
        self.assertFalse(self.cache.exists())
        self.pack("--name", "Speech")
        mf = ModelFile(str(self.out))
        meta = json.loads(mf.read("meta"))
        self.assertEqual(meta["name"], "Speech")
        self.assertEqual(set(mf.names()), {"meta", *meta["audio"]["sections"]})
        self.assertEqual(len(mf.names()), 8)
        self.assertNotIn("audio/decoder.onnx", mf.names())
        self.assertNotIn("audio/secret.txt", mf.names())
        self.assertTrue(all(mf.verify(name) for name in mf.names()))
        with patch("audio_pack._CHUNK", 4):
            dest = resolve_audio(self.out, self.cache)
        self.assertEqual(audio_files(dest), {"frontend": dest / "conv_frontend.onnx", "encoder": dest / "encoder.int8.onnx",
                                             "decoder": dest / "decoder.int8.onnx", "tokenizer": dest / "tokenizer"})
        for name, path in audio_members(self.src).items():
            self.assertEqual(audio_members(dest)[name].read_bytes(), path.read_bytes())

    def test_float_graphs_and_failed_overwrite(self):
        for role in ("encoder", "decoder"):
            (self.src / f"{role}.int8.onnx").rename(self.src / f"{role}.onnx")
        self.pack()
        self.assertIn("--force", self.pack(success=False))
        self.assertNotIn("audio/decoder.int8.onnx.data", ModelFile(str(self.out)).names())
        (self.src / "tokenizer/merges.txt").unlink()
        self.assertIn("merges.txt", self.pack("--force", success=False))
        self.assertTrue(ModelFile(str(self.out)).verify("audio/decoder.onnx"))

    def test_multipart(self):
        self.pack("--max-part-gb", "0.006")
        first = self.root / "speech-01.basalt"
        self.assertGreater(len(ModelFile(str(first)).parts), 1)
        model = resolve_audio(first, self.cache)
        for name, path in audio_members(self.src).items():
            self.assertEqual(audio_members(model)[name].read_bytes(), path.read_bytes())

    def test_corrupt_section_never_published(self):
        self.pack()
        offset, _ = ModelFile(str(self.out)).section("audio/encoder.int8.onnx")
        with self.out.open("r+b") as f:
            f.seek(offset)
            f.write(b"!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            resolve_audio(self.out, self.cache)
        self.assertFalse(list(self.cache.rglob("*.onnx")))

    def test_reject_unrelated_flags_and_input_overwrite(self):
        self.assertIn("standalone --audio", self.pack("--mmproj", "ignored", success=False))
        self.assertIn("choose --gguf", self.pack("--gguf", "file", "--checkpoint", "dir", success=False))
        self.out = self.src / "decoder.int8.onnx"
        self.assertIn("overwrite an audio input", self.pack("--force", success=False))
        self.assertEqual(self.out.read_bytes(), b"decoder.int8.onnx")

    def test_invalid_and_no_audio(self):
        self.out.write_bytes(b"short")
        with self.assertRaises(ValueError):
            resolve_audio(self.out, self.cache)
        writer = ModelWriter(str(self.out))
        writer.add_bytes("meta", b"{}")
        writer.close()
        with self.assertRaisesRegex(ValueError, "no audio sections"):
            resolve_audio(self.out, self.cache)
        self.assertFalse(self.cache.exists())

    def test_cache_identity_integrity_and_racing_readers(self):
        self.pack()
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            paths = list(pool.map(lambda _: resolve_audio(self.out, self.cache), range(3)))
        self.assertEqual(len(set(paths)), 1)
        name = "encoder.int8.onnx"
        (self.src / name).write_bytes(b"changed")
        self.pack("--force")
        other = resolve_audio(self.out, self.cache)
        self.assertNotEqual(other, paths[0])
        (other / name).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            resolve_audio(self.out, self.cache)

    def test_reject_noncanonical_sections(self):
        for name in ("audio/../escaped", "audio/C:/outside", "audio/tokenizer/..\\outside", "audio/decoder.onnx"):
            with self.subTest(name=name):
                writer = ModelWriter(str(self.out))
                for key, path in audio_members(self.src).items():
                    writer.add_file(key, str(path))
                writer.add_bytes(name, b"invalid")
                writer.close()
                with self.assertRaisesRegex(ValueError, "unexpected audio"):
                    resolve_audio(self.out, self.cache)
                self.assertFalse(self.cache.exists())

    def test_reject_redirected_file(self):
        path = self.src / "encoder.int8.onnx"
        path.unlink()
        try:
            path.symlink_to(self.src / "decoder.int8.onnx")
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaisesRegex(ValueError, "regular audio file"):
            audio_files(self.src)
