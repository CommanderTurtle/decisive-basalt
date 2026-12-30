"""Read a Flash-Next next-n block as the native one-layer drafter."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

import model_sections as S
import ggufq
from gguf_reader import BLOCK_GEOMETRY


@dataclass(frozen=True)
class _Part:
    name: str
    cols: int
    rows: int
    x: int = 0
    y: int = 0


def _values(raw, kind, name):
    values = S._dequantize(raw, kind)
    if not np.isfinite(values).all():
        raise S.ConvertError(f"{name}: non-finite draft weights")
    return values


def _scales(raw, size, name):
    if not np.isfinite(raw.reshape(-1, size)[:, :2].view("<f2")).all():
        raise S.ConvertError(f"{name}: non-finite draft scales")


def _checkpoint_name(name):
    # Use the BF16 writer's physical order so a tuned dense blob has the same offsets.
    return name if name.startswith(("fc_", "pre_fc_", "hyper_connection_mixer.")) else "layers.0." + name


class EmbeddedMtp:
    """Plan from headers only. Convert the projections in row batches and the experts one at a time."""

    tuned = tuned_sha256 = None

    def __init__(self, model, layer):
        self.model = model
        prefix = f"blk.{layer}."
        self.info = {name: t for name, (_, t, _) in model.where.items() if name.startswith(prefix)}
        self.parts = {}
        self.dense_lines = []
        self.hashes = {}
        h, ff, ne = S.MTP_H, S.MTP_FF, S.MTP_NE
        hc, lr, hd, nq, nk = 4, 320, 256, 24, 2
        width = hc * h
        meta = model.files[0].metadata
        # A pruned trunk shares its top-k with the drafter, but not its expert count.
        for key, value in {"embedding_length": h, "expert_used_count": 10,
                           "attention.head_count": nq, "attention.head_count_kv": nk,
                           "attention.key_length": hd, "attention.value_length": hd,
                           "expert_feed_forward_length": ff, "expert_shared_feed_forward_length": ff,
                           "hyper_connection.count": hc, "hyper_connection.low_rank": lr}.items():
            actual = meta.get("qwen4exp." + key, value)
            if actual != value:
                raise S.ConvertError(f"embedded drafter needs qwen4exp.{key}={value}, got {actual}")

        def name(src):
            return prefix + src + ".weight"

        def require(src, cols, rows=1, count=1):
            key = name(src)
            t = self.info.get(key)
            if t is None:
                raise S.ConvertError(f"embedded drafter is missing {key}")
            shape = tuple(t.shape)
            if not 1 <= len(shape) <= 4 or shape + (1,) * (4 - len(shape)) != (cols, rows, count, 1):
                raise S.ConvertError(f"{key}: expected [{cols}, {rows}, {count}], got {t.shape}")
            kind = t.type_name
            if kind not in ggufq.GGMLQuantizationType.__members__ and not (kind == "Q2_0" and count == ne):
                raise S.ConvertError(f"{key}: unsupported drafter encoding {kind}")
            if cols % BLOCK_GEOMETRY[kind][0]:
                raise S.ConvertError(f"{key}: {cols} columns do not hold whole {kind} blocks")
            return key

        def add(dst, src, cols, rows=1):
            self.parts[dst + ".weight"] = [_Part(require(src, cols, rows), cols, rows)]

        # The two projections are adjacent within each row, unlike the stacked hyper-connection rows.
        eh = require("nextn.eh_proj", 2 * h, h)
        self.parts["fc_embedding.weight"] = [_Part(eh, h, h)]
        self.parts["fc_hidden.weight"] = [_Part(eh, h, h, x=h)]
        add("pre_fc_norm_embedding", "nextn.enorm", h)
        add("pre_fc_norm_hidden", "nextn.hnorm", width)
        for stem, dst in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection"),
                          ("nextn.hc_head", "hyper_connection_mixer")):
            add(dst + ".hc_norm", stem + "_norm", width)
            add(dst + ".input_mix_weight_up", stem + "_up", lr, width)
            if stem != "nextn.hc_head" and name(stem + "_down_inject") in self.info:
                both = require(stem + "_down_inject", width, lr + hc)
                self.parts[dst + ".input_mix_weight_down.weight"] = [_Part(both, width, lr)]
                self.parts[dst + ".block_inject_weight.weight"] = [_Part(both, width, hc, y=lr)]
            else:
                add(dst + ".input_mix_weight_down", stem + "_down", width, lr)
                if stem != "nextn.hc_head":
                    add(dst + ".block_inject_weight", stem + "_inject", width, hc)
        add("self_attn.q_proj", "attn_q", h, 2 * nq * hd)
        add("self_attn.k_proj", "attn_k", h, nk * hd)
        add("self_attn.v_proj", "attn_v", h, nk * hd)
        add("self_attn.o_proj", "attn_output", nq * hd, h)
        add("self_attn.q_norm", "attn_q_norm", hd)
        add("self_attn.k_norm", "attn_k_norm", hd)
        # The draft attention is dense. Keep the checkpoint's indexer when supplied.
        if any(n.startswith(prefix + "indexer.") for n in self.info):
            self.parts["self_attn.indexer.index_qk_proj.weight"] = [
                _Part(require(f"indexer.{role}_proj", h, rows), h, rows)
                for role, rows in (("q", 512), ("k", 128))]
            for role in ("q", "k"):
                add(f"self_attn.indexer.{role}_layernorm", f"indexer.{role}_norm", 128)
        add("mlp.gate", "ffn_gate_inp", h, ne)
        add("mlp.shared_expert_gate", "ffn_gate_inp_shexp", h)
        for role in ("gate", "up", "down"):
            cols, rows = (ff, h) if role == "down" else (h, ff)
            add(f"mlp.shared_expert.{role}_proj", f"ffn_{role}_shexp", cols, rows)
        if name("ffn_gate_up_exps") in self.info:
            self.experts = [require("ffn_gate_up_exps", h, 2 * ff, ne)]
        else:
            self.experts = [require(f"ffn_{role}_exps", h, ff, ne) for role in ("gate", "up")]
        self.experts.append(require("ffn_down_exps", ff, h, ne))
        extra = self.info.keys() - {p.name for parts in self.parts.values() for p in parts} - set(self.experts)
        if extra:
            raise S.ConvertError(f"unrecognized embedded draft tensors: {', '.join(sorted(extra))}")

    def _raw(self, name):
        raw = self.model.bytes(name)
        if raw.nbytes != self.info[name].expected_bytes():
            raise S.ConvertError(f"{name}: unexpected draft tensor byte count {raw.nbytes}")
        return raw

    def _dense_part(self, part, target):
        name = part.name
        t = self.info[name]
        raw = self._raw(name)
        if name not in self.hashes:
            self.hashes[name] = hashlib.sha256(raw).hexdigest()
        block, size = BLOCK_GEOMETRY[t.type_name]
        start = part.x // block * size
        rows = raw.reshape(-1, t.shape[0] // block * size)
        rows = rows[part.y:part.y + part.rows, start:start + part.cols // block * size]
        batch = max(1, (1 << 20) // part.cols)
        for i in range(0, part.rows, batch):
            chunk = rows[i:i + batch].reshape(-1)
            if target == "q8_0" and t.type_name == "Q8_0":
                _scales(chunk, 34, name)
                yield chunk.tobytes()
            elif target == "bf16":
                try:
                    yield S.bf16_bytes(chunk, t.type_name)
                except ValueError as e:
                    raise S.ConvertError(f"{name}: {e}") from e
            else:
                values = _values(chunk, t.type_name, name)
                if target == "f32":
                    # GGUF already carries the +1 applied to the checkpoint's RMSNorm weights.
                    yield values.astype("<f4", copy=False).tobytes()
                else:
                    data = S.q8_0(values)
                    _scales(np.frombuffer(data, dtype=np.uint8), 34, name)
                    yield data

    def dense_chunks(self):
        self.dense_lines.clear()
        off = 0
        for name in sorted(self.parts, key=_checkpoint_name):
            parts = self.parts[name]
            target = "q8_0" if name in S.MTP_Q8 else "f32" if "norm" in name else "bf16"
            pad = (-off) % 256
            if pad:
                yield bytes(pad)
                off += pad
            start = off
            for part in parts:
                for chunk in self._dense_part(part, target):
                    yield chunk
                    off += len(chunk)
            rows = sum(p.rows for p in parts)
            self.dense_lines.append(f"{name} {target} {rows} {parts[0].cols} {start} {off - start}")

    def dense_index(self):
        return ("\n".join(self.dense_lines) + "\n").encode()

    def expert_chunks(self):
        arrays = [self._raw(n).reshape(S.MTP_NE, -1) for n in self.experts]
        digests = [hashlib.sha256() for _ in arrays]
        for e in range(S.MTP_NE):
            matrices = []
            for name, array, digest in zip(self.experts, arrays, digests):
                raw = array[e]
                digest.update(raw)
                t = self.info[name]
                q = raw if t.type_name == "Q2_0" else S.q2_0(_values(raw, t.type_name, name))
                _scales(q, 18, name)
                matrices.append(q.reshape(t.shape[1], t.shape[0] // 64, 18))
            gu = matrices[0] if len(matrices) == 2 else np.concatenate(matrices[:-1])
            yield S.mtp_blob(gu, matrices[-1])
        self.hashes.update({name: digest.hexdigest() for name, digest in zip(self.experts, digests)})

    def source_sha256(self):
        if self.hashes.keys() != self.info.keys():
            raise S.ConvertError("incomplete embedded drafter conversion")
        return hashlib.sha256(json.dumps(self.hashes, sort_keys=True).encode()).hexdigest()
