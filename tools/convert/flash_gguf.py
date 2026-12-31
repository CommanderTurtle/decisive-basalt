"""Normalize Flash Next exporter layouts into v1 tensor views, without editing a shard."""

import copy
import re
from dataclasses import replace
from itertools import accumulate
from pathlib import Path

from gguf_reader import BLOCK_GEOMETRY, GGUFFile
from model_sections import ConvertError, PLE_DIM

TABLE = "per_layer_token_embd.weight"
# v1 hashes with these constants in src/kernels/ngram.cpp, independent of the pack.
VOCAB = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
         20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171]
PLE = {
    "qwen4exp.embedding_length_per_layer_input": PLE_DIM,
    "qwen4exp.ple.layers": [1],
    "qwen4exp.ple.ngram_size": 3,
    "qwen4exp.ple.heads_per_ngram": 8,
    "qwen4exp.ple.conv_kernel": 4,
    "qwen4exp.ple.eos_token_id": 248044,
    "qwen4exp.ple.image_token_id": 248056,
    "qwen4exp.ple.layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
    "qwen4exp.ple.head_offsets": list(accumulate(VOCAB, initial=0))[:-1],
    "qwen4exp.ple.head_vocab_sizes": VOCAB,
}


def _shape(t):
    shape = t.shape[:]
    while len(shape) > 1 and shape[-1] == 1:
        shape.pop()
    if not shape or min(shape) < 1:
        raise ConvertError(f"{t.name}: invalid shape {t.shape}")
    return replace(t, shape=shape)


def _table(model, kv, path):
    if path:
        path = Path(path)
        if TABLE in model.where:
            raise ConvertError("the model already has a PLE table; omit --ple")
        g = GGUFFile(path)
        if len(g.tensors) != 1 or g.tensors[0].name != TABLE or g.metadata.get("split.count", 1) != 1:
            raise ConvertError(f"{path.name}: --ple needs a standalone {TABLE} GGUF")
        if g.metadata.get("general.architecture", "qwen4exp") != "qwen4exp":
            raise ConvertError(f"{path.name}: --ple needs a Flash Next table")
        t = _shape(g.tensors[0])
        size = path.stat().st_size
        if t.expected_bytes() is None or g.data_start + t.offset + t.expected_bytes() > size:
            raise ConvertError(f"{path.name}: unsupported or truncated {TABLE}")
        model.paths.append(path)
        model.files.append(g)
        model.sizes.append(size)
        model.where[TABLE] = (g, t, path)
    elif not any(key in kv for key in PLE) and "blk.1.ple_key.weight" not in model.where:
        return
    if TABLE not in model.where:
        raise ConvertError("missing per_layer_token_embd.weight; give --ple TABLE.gguf from the same posttrain")
    g, t, p = model.where[TABLE]
    check_table(t, p, kv, g.metadata)
    for key in PLE:
        if key in g.metadata:
            kv.setdefault(key, g.metadata[key])


def check_table(t, p, *metadata):
    if t.type_name not in ("Q8_0", "Q5_0", "IQ4_NL"):
        raise ConvertError(f"{p.name}: v1 needs a Q8_0, Q5_0 or IQ4_NL PLE table")
    if len(t.shape) != 2 or t.shape[0] != PLE_DIM or t.shape[1] < sum(VOCAB):
        raise ConvertError(f"{p.name}: expected PLE width {PLE_DIM} and at least {sum(VOCAB)} rows, got {t.shape}")
    for key, value in PLE.items():
        if any(key in md and md[key] != value for md in metadata):
            raise ConvertError(f"{key} does not match v1's Flash Next PLE lookup")


def _draft(model, kv):
    markers = {int(m[1]) for name in model.where if (m := re.match(r"blk\.(\d+)\.nextn\.", name))}
    n = kv.get("qwen4exp.block_count", 0)
    k = kv.get("qwen4exp.nextn_predict_layers", 0)
    if not markers and not k:
        return
    if "qwen4exp.nextn_predict_layers" not in kv and markers == {48} and n in (48, 49):
        k = 1
    if k != 1 or len(markers) != 1 or not isinstance(n, int) or n < 1:
        raise ConvertError("expected one final blk.N.nextn.* draft block and qwen4exp.nextn_predict_layers=1")
    layer = markers.pop()
    if not layer or layer not in (n - 1, n):
        raise ConvertError(f"blk.{layer}.nextn is not the final block of block_count {n}")
    draft = copy.copy(model)
    draft.where = {name: row for name, row in model.where.items() if name.startswith(f"blk.{layer}.")}
    for name in draft.where:
        del model.where[name]
    model.draft, model.draft_layer = draft, layer
    kv.pop("qwen4exp.nextn_predict_layers", None)
    kv["qwen4exp.block_count"] = layer
    if layer != n:
        for key, v in kv.items():
            if (key.startswith("qwen4exp.") and not key.startswith("qwen4exp.ple.")
                    and isinstance(v, list) and len(v) == n):
                kv[key] = v[:layer]


def _rows(kv):
    def dim(key):
        v = kv.get("qwen4exp." + key, 0)
        if not isinstance(v, int) or v < 0:
            raise ConvertError(f"invalid qwen4exp.{key}")
        return v
    state = dim("ssm.state_size")
    groups, heads = dim("ssm.group_count"), dim("ssm.time_step_rank")
    rank, hc = dim("hyper_connection.low_rank"), dim("hyper_connection.count")
    return {
        "attn_qkv_gate": (("attn_qkv", (2 * groups + heads) * state), ("attn_gate", heads * state)),
        "ssm_beta_alpha": (("ssm_beta", heads), ("ssm_alpha", heads)),
        "hc_attn_down_inject": (("hc_attn_down", rank), ("hc_attn_inject", hc)),
        "hc_ffn_down_inject": (("hc_ffn_down", rank), ("hc_ffn_inject", hc)),
    }


def _unfuse(model, kv):
    layout = _rows(kv)
    where = {}
    for name, (g, t, p) in model.where.items():
        m = re.fullmatch(r"(blk\.\d+\.)(\w+)\.weight", name)
        if not m or m[2] not in layout:
            where[name] = g, t, p
            continue
        parts = layout[m[2]]
        block, size = BLOCK_GEOMETRY[t.type_name]
        rows = sum(n for _, n in parts)
        if (len(t.shape) != 2 or t.shape[0] % block or t.shape[1] != rows
                or (m[2] == "attn_qkv_gate" and not kv.get("qwen4exp.ssm.group_count"))
                or any(n <= 0 for _, n in parts)):
            raise ConvertError(f"{name}: cannot split {t.shape} into {parts}; check SSM and hyper-connection geometry")
        offset = t.offset
        for role, n in parts:
            key = m[1] + role + ".weight"
            if key in model.where or key in where:
                raise ConvertError(f"{p.name}: fused {name} duplicates {key}")
            where[key] = g, replace(t, name=key, shape=[t.shape[0], n], offset=offset), p
            offset += t.shape[0] // block * size * n
    model.where = where


def prepare(model, kv, ple):
    model.draft = None
    if kv.get("general.architecture") != "qwen4exp":
        if ple:
            raise ConvertError("--ple needs a Flash Next qwen4exp GGUF")
        return
    model.where = {name: (g, _shape(t), p) for name, (g, t, p) in model.where.items()}
    _draft(model, kv)
    _unfuse(model, kv)
    _table(model, kv, ple)


def check_body(kv, experts):
    if kv.get("general.architecture") != "qwen4exp":
        return
    if "qwen4exp.embedding_length" in kv:
        for key, expected in (("block_count", 48), ("embedding_length", 2560),
                              ("attention.head_count", 24), ("attention.head_count_kv", 2)):
            if kv.get("qwen4exp." + key) != expected:
                raise ConvertError(f"v1 Flash Next requires qwen4exp.{key}={expected}")
        for key in ("expert_count", "expert_used_count"):
            value = kv.get("qwen4exp." + key)
            if not isinstance(value, int) or not 0 < value <= experts.n_expert:
                raise ConvertError(f"invalid qwen4exp.{key}: {value}")
    for key, expected in (("block_count", experts.n_layers), ("expert_count", experts.n_expert)):
        value = kv.get("qwen4exp." + key, expected)
        if value != expected:
            raise ConvertError(f"qwen4exp.{key} declares {value}, found {expected} in the body")
