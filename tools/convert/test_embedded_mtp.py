"""CPU checks for the next-n GGUF to native drafter conversion."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_sections as S  # noqa: E402
from embedded_mtp import EmbeddedMtp  # noqa: E402
from gguf_reader import GGML_TYPES, TensorInfo  # noqa: E402


def key(stem):
    return f"blk.48.{stem}.weight"


def source(fused_experts=False, fused_hc=True):
    """Flash-Next directory with trailing singleton axes and mixed encodings."""
    h, f, n = S.MTP_H, S.MTP_FF, S.MTP_NE
    d = 4 * h
    where = {}
    meta = {"qwen4exp.expert_count": n, "qwen4exp.expert_used_count": 10,
            "qwen4exp.embedding_length": h, "qwen4exp.expert_feed_forward_length": f}
    file = SimpleNamespace(metadata=meta)

    def add(stem, cols, rows=1, count=1, kind="Q4_0"):
        tq = next(i for i, label in GGML_TYPES.items() if label == kind)
        t = TensorInfo(key(stem), [cols, rows, count, 1], tq, kind, 0)
        where[t.name] = file, t, None

    add("nextn.eh_proj", 2 * h, h)
    add("nextn.enorm", h, kind="F32")
    add("nextn.hnorm", d, kind="F32")
    add("nextn.hc_head_norm", d, kind="F32")
    add("nextn.hc_head_down", d, 320)
    add("nextn.hc_head_up", 320, d)
    for stem in ("hc_attn", "hc_ffn"):
        add(stem + "_norm", d, kind="F32")
        add(stem + "_up", 320, d)
        if fused_hc:
            add(stem + "_down_inject", d, 324)
        else:
            add(stem + "_down", d, 320)
            add(stem + "_inject", d, 4)
    add("attn_k_norm", 256, kind="F32")
    add("attn_q_norm", 256, kind="F32")
    add("attn_q", h, 12288)
    add("attn_k", h, 512)
    add("attn_v", h, 512)
    add("attn_output", 6144, h)
    for role, rows in (("q", 512), ("k", 128)):
        add(f"indexer.{role}_proj", h, rows, kind="BF16")
        add(f"indexer.{role}_norm", 128, kind="F32")
    add("ffn_gate_inp", h, n, kind="F32")
    add("ffn_gate_inp_shexp", h, kind="F32")
    add("ffn_gate_shexp", h, f)
    add("ffn_up_shexp", h, f)
    add("ffn_down_shexp", f, h)
    if fused_experts:
        add("ffn_gate_up_exps", h, 2 * f, n)
    else:
        add("ffn_gate_exps", h, f, n)
        add("ffn_up_exps", h, f, n)
    add("ffn_down_exps", f, h, n)
    return SimpleNamespace(files=[file], where=where)


def payload(t):
    if t.type_name == "F32":
        return np.full(t.elements, 0.75, dtype="<f4").view(np.uint8)
    if t.type_name == "BF16":
        return np.full(t.elements, 0x4000 if "k_proj" in t.name else 0x3f80, dtype="<u2").view(np.uint8)
    cols, rows, count, _ = t.shape
    blocks = np.full((count, rows, cols // 32, 18), 0x99, dtype=np.uint8)
    blocks[..., :2] = [0, 60]  # fp16 scale 1
    if t.name == key("nextn.eh_proj"):
        blocks[:, :, cols // 64:, 2:] = 0xaa
    if "_down_inject." in t.name:
        blocks[:, 320:, :, 2:] = 0x66
    if t.name == key("ffn_gate_up_exps"):
        blocks[:, rows // 2:, :, 2:] = 0xaa
    if t.name == key("ffn_up_exps"):
        blocks[..., 2:] = 0xaa
    if t.name == key("ffn_down_exps"):
        blocks[..., 2:] = 0x77
    if count > 1:
        blocks[1, ..., 2:] = 0x88
    return blocks.reshape(-1)


class EmbeddedDraft(unittest.TestCase):
    def test_header_only(self):
        for fused in (False, True):
            model = source(fused, fused)
            mtp = EmbeddedMtp(model, 48)
            self.assertEqual(len(mtp.parts), 29)
            self.assertEqual(mtp.parts["self_attn.q_proj.weight"][0].rows, 12288)
            self.assertEqual(len(mtp.experts), 2 if fused else 3)

    def test_invalid_headers(self):
        model = source()
        model.files[0].metadata["qwen4exp.expert_used_count"] = 6
        with self.assertRaisesRegex(S.ConvertError, "expert_used_count"):
            EmbeddedMtp(model, 48)
        for stem in ("nextn.eh_proj", "hc_ffn_down_inject", "ffn_gate_inp_shexp", "ffn_down_exps"):
            model = source()
            model.where[key(stem)][1].shape[0] += 1
            with self.assertRaisesRegex(S.ConvertError, stem):
                EmbeddedMtp(model, 48)
        model = source()
        del model.where[key("nextn.hnorm")]
        with self.assertRaisesRegex(S.ConvertError, "missing.*nextn.hnorm"):
            EmbeddedMtp(model, 48)
        model = source()
        model.where[key("nextn.shared_head_head")] = model.where[key("ffn_gate_inp")]
        with self.assertRaisesRegex(S.ConvertError, "nextn.shared_head_head"):
            EmbeddedMtp(model, 48)

    def test_pruned_trunk_uses_full_draft_router(self):
        model = source()
        model.files[0].metadata["qwen4exp.expert_count"] = 384
        mtp = EmbeddedMtp(model, 48)
        self.assertEqual(mtp.parts["mlp.gate.weight"][0].rows, 512)
        model.where[key("ffn_gate_inp")][1].shape[1] = 384
        with self.assertRaisesRegex(S.ConvertError, "ffn_gate_inp"):
            EmbeddedMtp(model, 48)

    def test_short_read(self):
        model = source()
        model.bytes = lambda n: np.zeros(128, np.uint8)
        with self.assertRaisesRegex(S.ConvertError, "byte count"):
            next(EmbeddedMtp(model, 48).dense_chunks())

    @patch.multiple(S, MTP_H=64, MTP_FF=64, MTP_NE=2)
    def test_native_layout(self):
        model = source()
        raw = {n: payload(t) for n, (_, t, _) in model.where.items()}
        model.bytes = raw.__getitem__
        mtp = EmbeddedMtp(model, 48)
        dense = b"".join(mtp.dense_chunks())
        parts = {}
        for line in mtp.dense_index().decode().splitlines():
            name, kind, *fields = line.split()
            rows, cols, off, size = map(int, fields)
            self.assertEqual(off % 256, 0)
            self.assertEqual(size, rows * cols * {"f32": 4, "q8_0": 34 / 32, "bf16": 2}[kind])
            parts[name] = dense[off:off + size]
        self.assertEqual(len(parts), 29)
        order = [name if name.startswith(("fc_", "hyper_connection_mixer.", "pre_fc_"))
                 else "layers.0." + name for name in parts]
        self.assertEqual(order, sorted(order))
        for name, value in (("fc_embedding", 1), ("fc_hidden", 2)):
            self.assertEqual(parts[name + ".weight"], S.q8_0(np.full((64, 64), value)))
        self.assertEqual(parts["pre_fc_norm_hidden.weight"], raw[key("nextn.hnorm")].tobytes())
        self.assertEqual(parts["mlp.shared_expert_gate.weight"], np.full(64, 0x3f40, "<u2").tobytes())
        for stem in ("attn_hyper_connection", "mlp_hyper_connection"):
            self.assertEqual(parts[stem + ".input_mix_weight_down.weight"], np.full(256 * 320, 0x3f80, "<u2").tobytes())
            self.assertEqual(parts[stem + ".block_inject_weight.weight"], np.full(256 * 4, 0xc000, "<u2").tobytes())
        qk = np.vstack((np.ones((512, 64)), np.full((128, 64), 2)))
        self.assertEqual(parts["self_attn.indexer.index_qk_proj.weight"], S.q8_0(qk))
        gu = np.vstack((np.ones((64, 64)), np.full((64, 64), 2)))
        dn = np.full((64, 64), -1)
        blobs = [S.mtp_blob(S.q2_0(gu * factor).reshape(128, 1, 18),
                            S.q2_0(dn * factor).reshape(64, 1, 18)) for factor in (1, 0)]
        self.assertEqual(list(mtp.expert_chunks()), blobs)
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
        self.assertEqual(mtp.source_sha256(), hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
        model = source(fused_experts=True)
        model.bytes = lambda name: payload(model.where[name][1])
        self.assertEqual(list(EmbeddedMtp(model, 48).expert_chunks()), blobs)

    @patch.multiple(S, MTP_H=64, MTP_FF=64, MTP_NE=2)
    def test_native_encodings(self):
        model = source(fused_experts=True)
        eh = model.where[key("nextn.eh_proj")][1]
        eh.type_name, eh.type_id = "Q8_0", 8
        rows = np.arange(64 * 136, dtype=np.uint8).reshape(64, 136)
        rows.reshape(-1, 34)[:, :2] = [0, 60]
        model.bytes = lambda n: rows.reshape(-1)
        self.assertEqual(next(EmbeddedMtp(model, 48).dense_chunks()), rows[:, :68].tobytes())
        rows[0, :2] = [0, 124]
        with self.assertRaisesRegex(S.ConvertError, "non-finite"):
            next(EmbeddedMtp(model, 48).dense_chunks())
        for role in ("gate_up", "down"):
            tensor = model.where[key(f"ffn_{role}_exps")][1]
            tensor.type_name, tensor.type_id = "Q2_0", 42
        model.bytes = lambda n: np.full(model.where[n][1].expected_bytes(), 42, dtype=np.uint8)
        self.assertEqual(list(EmbeddedMtp(model, 48).expert_chunks()), [bytes([42]) * (192 * 18)] * 2)
