"""Flash Next inputs: real section writes from small, deliberately padded GGUFs."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_convert import TinyConversion, convert, GGUFWriter, S  # noqa: E402
import flash_gguf as flash  # noqa: E402


class FlashConversion(TinyConversion):
    def setUp(self):
        super().setUp()
        self.shards = [self.t / f"flash-{i:05d}-of-00002.gguf" for i in (1, 2)]
        self.table = self.t / "table.gguf"
        self.qkv = bytes(range(34 * 4))
        self.rows = bytes(range(170)) * 4
        small = patch.object(flash, "VOCAB", [1, 2])
        small.start()
        self.addCleanup(small.stop)
        self.write_table()
        self.write_body()

    def write_table(self, rank=4, fmt="Q8_0", meta=None):
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        for key, value in (meta or {}).items():
            g.add(key, value)
        g.add_raw(flash.TABLE, [160, rank, 1, 1], fmt, self.rows[:rank * 170])
        g.write(self.table)

    def write_body(self, draft=False, duplicate=False, bad=False):
        a, b = GGUFWriter(), GGUFWriter()
        a.add("general.architecture", "qwen4exp")
        a.add("qwen4exp.block_count", 2 if draft else 1)
        a.add("qwen4exp.ssm.state_size", 1)
        a.add("qwen4exp.ssm.group_count", 1)
        a.add("qwen4exp.ssm.time_step_rank", 2 if bad else 1)
        a.add("qwen4exp.hyper_connection.count", 4)
        a.add("qwen4exp.hyper_connection.low_rank", 320)
        a.add("qwen4exp.embedding_length_per_layer_input", 160)
        a.add_raw("blk.0.attn_qkv_gate.weight", [32, 4, 1, 1], "Q8_0", self.qkv)
        a.add_f32("blk.0.ffn_gate_inp.weight", self.router)
        a.add_f32("blk.0.ssm_beta_alpha.weight", np.arange(8).reshape(4, 2, 1, 1))
        for kind in ("attn", "ffn"):
            b.add_f32(f"blk.0.hc_{kind}_down_inject.weight", np.arange(1296).reshape(4, 324, 1, 1))
        for role in S.ROLES:
            b.add_f32(f"blk.0.ffn_{role}_exps.weight", self.experts[0, role][..., None])
        if duplicate:
            b.add_raw("blk.0.attn_gate.weight", [32, 1], "Q8_0", self.qkv[:34])
        if draft:
            a.add("qwen4exp.nextn_predict_layers", 1)
            a.add("qwen4exp.attention.recurrent_layers", [True, False])
            if draft is True:
                b.add_f32("blk.1.nextn.enorm.weight", self.embd)
            else:
                from test_embedded_mtp import payload
                for name, (_, t, _) in draft.where.items():
                    b.add_raw(name.replace("blk.48.", "blk.1."), t.shape, t.type_name, payload(t).tobytes())
        for i, g in enumerate((a, b)):
            g.add("split.count", 2)
            g.add("split.no", i)
            g.add("split.tensors.count", len(a.tensors) + len(b.tensors))
            g.write(self.shards[i])

    def run_pack(self, **opts):
        convert.convert(self.args(gguf=[self.shards[0]], compat_bf16=True, ple=self.table, **opts))

    def test_separate_table_padded_experts_and_fused_row_views(self):
        self.run_pack()
        m = self.model()
        meta = json.loads(m.read("meta"))
        self.assertTrue(all(m.verify(s) for s in m.names()))
        self.assertEqual(meta["gguf_kv"]["split.count"], 2)
        self.assertEqual([s["path"] for s in meta["sources"]][:3], [p.name for p in self.shards + [self.table]])
        data = m.read("gguf")
        tensors = meta["tensors"]

        def raw(name):
            i = tensors[name]
            return data[i["offset"]:i["offset"] + i["bytes"]]

        self.assertEqual(raw(flash.TABLE), self.rows)
        self.assertEqual(tensors[flash.TABLE]["shape"], [160, 4])
        self.assertEqual(raw("blk.0.attn_qkv.weight"), self.qkv[:102])
        self.assertEqual(raw("blk.0.attn_gate.weight"), self.qkv[102:])
        self.assertNotIn("blk.0.attn_qkv_gate.weight", tensors)
        for kind in ("attn", "ffn"):
            self.assertEqual(raw(f"blk.0.hc_{kind}_inject.weight"), np.arange(1280, 1296, dtype="<f4").tobytes())
        self.assertEqual(raw("blk.0.ssm_alpha.weight"), np.arange(4, 8, dtype="<f4").tobytes())

    @patch.dict("gguf_writer.TYPE_IDS", IQ4_NL=20)
    def test_splice_stored_ple(self):
        self.write_table(fmt="IQ4_NL")
        self.run_pack()
        base = self.model()
        self.write_table()
        out = self.t / "q8.basalt"

        def run(donor, target, *extra):
            with patch.object(sys, "argv", ["convert.py", "--splice", base.path, "--ple", str(donor),
                                             "--out", str(target), *extra]):
                convert.main()

        run(self.table, out, "--dry-run")
        self.assertFalse(out.exists())
        run(self.table, out)
        for version in (1, 2):
            with out.open("r+b") as f:
                f.seek(8)
                f.write(version.to_bytes(4, "little"))
            target = self.t / f"copied-{version}.basalt"
            run(out, target)
            m = convert.ModelFile(str(target))
            self.assertTrue(all(m.verify(s) for s in m.names()))
            for sec in set(base.names()) - {"gguf", "meta"}:
                self.assertEqual(m.read(sec), base.read(sec))
            t = json.loads(m.read("meta"))["tensors"][flash.TABLE]
            self.assertEqual((t["type"], t["type_id"]), ("Q8_0", 8))
            self.assertEqual(m.read("gguf")[t["offset"]:t["offset"] + t["bytes"]], self.rows)
        self.write_table(meta={"qwen4exp.ple.ngram_size": 4})
        with self.assertRaisesRegex(SystemExit, "ngram_size"):
            run(self.table, self.t / "bad.basalt")
        with self.assertRaisesRegex(SystemExit, "differ"):
            run(out, base.path, "--force")
        self.assertTrue(all(base.verify(s) for s in base.names()))

    def test_splice_conversion_records(self):
        self.run_pack()
        original = self.model()
        meta = json.loads(original.read("meta"))
        base, out = self.t / "base.basalt", self.t / "new.basalt"
        args = ["convert.py", "--splice", str(base), "--ple", original.path, "--out", str(out)]
        for records in (None, {"tensors": None}, {"tensors": [None]}, {"tensors": [{"name": flash.TABLE}] * 2}):
            with self.subTest(records=records):
                writer = convert.ModelWriter(str(base))
                writer.add_bytes("gguf", original.read("gguf"))
                writer.add_bytes("meta", json.dumps(dict(meta, conversions=records)).encode())
                writer.close()
                for flags in (["--dry-run"], []):
                    with patch.object(sys, "argv", args + flags), self.assertRaisesRegex(SystemExit, r"meta\.conversions"):
                        convert.main()
                    self.assertFalse(out.exists())

    def test_dry_run_never_maps_or_writes(self):
        with patch.object(S.SourceModel, "bytes", side_effect=AssertionError):
            self.run_pack(dry_run=True)
        self.assertFalse((self.t / "out.basalt").exists())
        self.assertFalse((self.t / "out.basalt.partial").exists())

    @patch.multiple(S, MTP_H=64, MTP_FF=64, MTP_NE=2)
    @patch.dict("gguf_writer.TYPE_IDS", Q4_0=2, BF16=30)
    def test_embedded_mtp_and_vision_in_one_pack(self):
        from test_embedded_mtp import source
        self.write_body(draft=source())
        self.run_pack()
        model = self.model()
        meta = json.loads(model.read("meta"))
        self.assertEqual(meta["mtp"]["gguf_block"], 1)
        self.assertEqual(meta["mtp"]["expert_format"], "q2_0")
        self.assertEqual(len(model.read("mtp/dense.index").splitlines()), 29)
        self.assertEqual(len(model.read("mtp/experts")), 2 * 3 * 64 * 18)
        self.assertEqual(model.read("vision/mmproj"), self.mmproj)
        self.assertTrue(all(model.verify(s) for s in model.names()))

    def test_draft_never_becomes_a_body_layer(self):
        self.write_body(draft=True)
        with self.assertRaisesRegex(SystemExit, "embedded drafter"):
            self.run_pack()
        self.run_pack(no_mtp=True)
        meta = json.loads(self.model().read("meta"))
        self.assertIsNone(meta["mtp"])
        self.assertFalse(any(n.startswith("blk.1.") for n in meta["tensors"]))
        self.assertNotIn("qwen4exp.nextn_predict_layers", meta["gguf_kv"])
        self.assertEqual(meta["gguf_kv"]["qwen4exp.block_count"], 1)
        self.assertEqual(meta["gguf_kv"]["qwen4exp.attention.recurrent_layers"], [True])

    def test_bad_table_or_fused_rows_fail_before_writing(self):
        with self.assertRaisesRegex(SystemExit, "give --ple"):
            convert.convert(self.args(gguf=[self.shards[0]], compat_bf16=True))
        self.write_table(fmt="F32")
        with self.assertRaisesRegex(SystemExit, "truncated"):
            self.run_pack()
        self.write_table(rank=2)
        with self.assertRaisesRegex(SystemExit, "at least 3 rows"):
            self.run_pack()
        self.write_table(meta={"qwen4exp.ple.ngram_size": 4})
        with self.assertRaisesRegex(SystemExit, "PLE lookup"):
            self.run_pack()
        self.write_table()
        self.write_body(duplicate=True)
        with self.assertRaisesRegex(SystemExit, "duplicates"):
            self.run_pack()
        self.write_body(bad=True)
        with self.assertRaisesRegex(SystemExit, "cannot split"):
            self.run_pack()
        self.assertFalse((self.t / "out.basalt.partial").exists())

    def test_output_must_not_overwrite_a_source_or_pending_pack(self):
        with self.assertRaisesRegex(SystemExit, "overwrite input"):
            self.run_pack(out=self.table, force=True)
        pending = self.t / "out.basalt.partial"
        pending.write_bytes(b"pending")
        with self.assertRaisesRegex(SystemExit, "already exists"):
            self.run_pack()
        self.assertEqual(pending.read_bytes(), b"pending")


if __name__ == "__main__":
    unittest.main()
