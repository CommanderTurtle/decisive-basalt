import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_vision import prepare_mmproj, vision_sections  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


def s(x: bytes) -> bytes:
    return struct.pack("<Q", len(x)) + x


def kv(key, vtype, payload):
    return s(key.encode()) + struct.pack("<I", vtype) + payload


def gguf(entries, tensors=b"", n_tensors=0):
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, len(entries)) + b"".join(entries) + tensors


ENTRIES = [kv("general.architecture", 8, s(b"qwen")), kv("split.count", 4, struct.pack("<I", 3)),
           kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + s(b"a") + s(b"bb")),
           kv("x.f", 9, struct.pack("<IQ", 6, 2) + b"\0" * 8)]


class Pack(unittest.TestCase):
    def test_f16_projector(self):
        layout = {"v.patch_embd.weight": (2, 2, 2, 2), "mm.0.weight": (2, 2), "mm.0.bias": (2,)}
        with tempfile.TemporaryDirectory() as d, patch("pack_vision._vision_layout", side_effect=lambda *_: layout.copy()):
            g = GGUFWriter()
            g.add("general.file_type", 1, "u32")
            g.add_raw("v.patch_embd.weight", [2, 2, 2, 2], "F16", struct.pack("<16e", *range(16)))
            g.add_raw("mm.0.weight", [2, 2, 1, 1], "F16", struct.pack("<4e", 1, -0.375, 1 + 1 / 256, 1 + 3 / 256))
            g.add_raw("mm.0.bias", [2], "F32", struct.pack("<2f", 3.5, -7))
            src = g.write(Path(d) / "in.gguf")
            before = src.read_bytes()
            self.assertEqual(prepare_mmproj(src, None), src)
            self.assertEqual(list(Path(d).iterdir()), [src])
            out = prepare_mmproj(src, Path(d))
            self.assertEqual(src.read_bytes(), before)
            self.assertEqual(prepare_mmproj(out, Path(d)), out)
            result = GGUFFile(out)
            self.assertEqual(result.metadata["general.file_type"], 32)
            self.assertEqual([(t.type_name, t.offset) for t in result.tensors],
                             [("F32", 0), ("BF16", 64), ("F32", 96)])
            data = out.read_bytes()[result.data_start:]
            self.assertEqual(data[:64], struct.pack("<16f", *range(16)))
            self.assertEqual(data[64:72], struct.pack("<4H", 0x3f80, 0xbec0, 0x3f80, 0x3f82))
            self.assertEqual(data[96:104], struct.pack("<2f", 3.5, -7))
            out.write_bytes(out.read_bytes()[:-32])
            with self.assertRaisesRegex(ValueError, "extent"):
                prepare_mmproj(out, None)

    def test_wrong_projector(self):
        with tempfile.TemporaryDirectory() as d:
            g = GGUFWriter()
            g.add("general.architecture", "clip")
            g.add("clip.projector_type", "qwen3vl_merger")
            g.add("clip.vision.block_count", 1)
            g.add("clip.vision.projection_dim", 2048)
            for i in range(12):
                g.add_raw(f"v.{i}", [1], "F32", bytes(4))
            src = g.write(Path(d) / "wrong.gguf")
            with self.assertRaisesRegex(ValueError, "projection width 2048 differs from text width 2560"):
                prepare_mmproj(src, None)

    def test_quantized_projector(self):
        with tempfile.TemporaryDirectory() as d, patch("pack_vision._vision_layout", return_value={"mm.0.weight": (32, 1)}):
            g = GGUFWriter()
            g.add_raw("mm.0.weight", [32, 1], "Q8_0", bytes(34))
            with self.assertRaisesRegex(ValueError, "unsupported Q8_0"):
                prepare_mmproj(g.write(Path(d) / "quant.gguf"), None)

    def test_truncated_last_metadata_value(self):
        with tempfile.TemporaryDirectory() as d:
            shard = Path(d) / "shard.gguf"
            shard.write_bytes(gguf(ENTRIES)[:-1])
            with self.assertRaisesRegex(struct.error, "truncated GGUF metadata"):
                vision_sections(shard, [shard])

    def test_sections(self):
        with tempfile.TemporaryDirectory() as d:
            mm, shard = os.path.join(d, "mm.gguf"), os.path.join(d, "s1.gguf")
            with open(mm, "wb") as f:
                f.write(b"M" * 10)
            with open(shard, "wb") as f:
                f.write(gguf(ENTRIES, b"T" * 100, n_tensors=1))
            (n1, b1, p1, o1, z1), (n2, b2, p2, o2, z2) = vision_sections(mm, [shard])
            self.assertEqual((n1, b1, p1, o1, z1), ("vision/mmproj", None, mm, 0, 10))
            self.assertEqual((n2, p2, o2, z2), ("vision/text_vocab", None, 0, len(b2)))
            self.assertEqual(b2[:4], b"GGUF")
            self.assertEqual(struct.unpack_from("<IQQ", b2, 4), (3, 0, 3))
            self.assertNotIn(b"split.count", b2)
            self.assertIn(b"tokenizer.ggml.tokens", b2)
            self.assertEqual(len(b2) % 32, 0)

    def test_no_tokenizer(self):
        with tempfile.TemporaryDirectory() as d:
            mm, shard = os.path.join(d, "mm.gguf"), os.path.join(d, "s1.gguf")
            with open(mm, "wb") as f:
                f.write(b"M")
            with open(shard, "wb") as f:
                f.write(gguf(ENTRIES[:1]))
            with self.assertRaises(ValueError):
                vision_sections(mm, [shard])


if __name__ == "__main__":
    unittest.main()
