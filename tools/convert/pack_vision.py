"""The sections the vision sidecar reads from a .basalt file:

    vision/mmproj       the projector GGUF, whole
    vision/text_vocab   a vocab-only GGUF of the text model (metadata without tensors or split keys), used for the
                        image-marker tokenizer

vision_sections(mmproj_path, native_paths) -> [(section_name, bytes_or_None, src_path_or_None, offset, size)]"""
from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile  # noqa: E402

GGUF_MAGIC = b"GGUF"
ALIGNMENT = 32
# value type id -> fixed size; strings and arrays are walked
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _vision_layout(g, hidden):
    """GGML input-first shapes and types read by both vision encoders."""
    kv = g.metadata
    if kv.get("general.architecture") != "clip" or kv.get("clip.projector_type") != "qwen3vl_merger":
        raise ValueError(f"{g.path}: expected a qwen3vl_merger vision projector")
    e, f = 1152, 4304
    n = kv.get("clip.vision.block_count")
    p = kv.get("clip.vision.projection_dim")
    if not isinstance(n, int) or not 1 <= n <= len(g.tensors) // 12 or not isinstance(p, int) or p <= 0:
        raise ValueError(f"{g.path}: invalid vision layer count or projection width")
    if hidden is not None and p != hidden:
        raise ValueError(f"{g.path}: vision projection width {p} differs from text width {hidden}")
    for key, value in (("embedding_length", e), ("feed_forward_length", f), ("attention.head_count", 16),
                       ("patch_size", 16), ("image_size", 768), ("spatial_merge_size", 2)):
        if kv.get("clip.vision." + key, 2 if key == "spatial_merge_size" else None) != value:
            raise ValueError(f"{g.path}: expected clip.vision.{key} = {value}")
    for key in ("image_mean", "image_std"):
        values = kv.get("clip.vision." + key)
        if (not isinstance(values, list) or len(values) != 3 or
                any(not isinstance(x, (float, int)) or not math.isfinite(x) or
                    (key == "image_std" and x <= 0) for x in values)):
            raise ValueError(f"{g.path}: expected three values for clip.vision.{key}")
    layout = {"v.patch_embd.weight": (16, 16, 3, e), "v.patch_embd.weight.1": (16, 16, 3, e),
              "v.patch_embd.bias": (e,), "v.position_embd.weight": (e, 2304),
              "v.post_ln.weight": (e,), "v.post_ln.bias": (e,)}
    for name, x, y in (("mm.0", 4 * e, 4 * e), ("mm.2", 4 * e, p)):
        layout[name + ".weight"] = (x, y)
        layout[name + ".bias"] = (y,)
    for i in range(n):
        prefix = f"v.blk.{i}."
        for name, x, y in (("ln1", 0, e), ("ln2", 0, e), ("attn_qkv", e, 3 * e),
                           ("attn_out", e, e), ("ffn_up", e, f), ("ffn_down", f, e)):
            layout[prefix + name + ".weight"] = (x, y) if x else (y,)
            layout[prefix + name + ".bias"] = (y,)
    return layout


def prepare_mmproj(path: Path, out_dir: Path | None, *, hidden: int | None = 2560) -> Path:
    """Validate without reading weights; normalize F16 once when writing the pack."""
    try:
        g = GGUFFile(path)
    except (struct.error, KeyError, OverflowError) as exc:
        raise ValueError(f"{path}: malformed vision projector header") from exc
    layout = _vision_layout(g, hidden)
    if (g.metadata.get("general.alignment", ALIGNMENT) != g.alignment or
            g.alignment < 8 or g.alignment > 4096 or g.alignment & (g.alignment - 1)):
        raise ValueError(f"{path}: invalid projector alignment")
    size = path.stat().st_size - g.data_start
    end = 0
    types = {}
    for t in sorted(g.tensors, key=lambda t: t.offset):
        shape = layout.pop(t.name, None)
        if shape is None or len(t.shape) > 4 or tuple(t.shape) != shape + (1,) * (len(t.shape) - len(shape)):
            raise ValueError(f"{path}: unexpected projector tensor {t.name} {t.shape}, expected {shape}")
        target = 30 if len(shape) == 2 and t.name != "v.position_embd.weight" else 0
        if t.type_id not in (target, 1):
            raise ValueError(f"{path}: unsupported {t.type_name} for {t.name}; use a BF16 or F16 projector")
        types[t.name] = target
        if t.offset < end or t.offset % g.alignment or t.offset + t.expected_bytes() > size:
            raise ValueError(f"{path}: invalid tensor extent for {t.name}")
        end = t.offset + t.expected_bytes()
    if layout:
        raise ValueError(f"{path}: missing projector tensor {next(iter(layout))}")
    if out_dir is None or all(t.type_id == types[t.name] for t in g.tensors):
        return path
    return _normalize_projector(g, types, out_dir / "mmproj-bf16.gguf")


def _normalize_projector(g, types, out):
    import numpy as np
    import ggufq

    with g.path.open("rb") as src, out.open("xb") as dst:
        header = bytearray(src.read(g.directory_start))
        if "general.file_type" in g.meta_ranges:
            lo, hi = g.meta_ranges["general.file_type"]
            header[lo + 8 + len("general.file_type"):hi] = struct.pack("<II", 4, 32)  # UINT32, MOSTLY_BF16
        dst.write(header)
        offset = 0
        for t in g.tensors:
            name = t.name.encode()
            dst.write(struct.pack("<Q", len(name)) + name)
            dst.write(struct.pack(f"<I{len(t.shape)}QIQ", len(t.shape), *t.shape, types[t.name], offset))
            offset += t.elements * (2 if types[t.name] == 30 else 4)
            offset += -offset % g.alignment
        dst.write(bytes(-dst.tell() % g.alignment))
        for t in g.tensors:
            src.seek(g.data_start + t.offset)
            remaining = t.expected_bytes()
            while remaining:
                block = src.read(min(remaining, 2 << 20))
                if not block:
                    raise ValueError(f"{g.path}: truncated projector tensor {t.name}")
                remaining -= len(block)
                if t.type_id == 1:
                    values = np.frombuffer(block, dtype="<f2").astype("<f4")
                    if not np.isfinite(values).all():
                        raise ValueError(f"{g.path}: non-finite F16 values in {t.name}")
                    block = ggufq.quantize(values, ggufq.GGMLQuantizationType.BF16) if types[t.name] == 30 else values
                dst.write(block)
            dst.write(bytes(-dst.tell() % g.alignment))
    return out


def _skip_value(buf: bytes, pos: int, vtype: int) -> int:
    if vtype in _FIXED:
        return pos + _FIXED[vtype]
    if vtype == 8:
        (n,) = struct.unpack_from("<Q", buf, pos)
        return pos + 8 + n
    if vtype == 9:
        etype, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        if etype in _FIXED:
            return pos + _FIXED[etype] * count
        for _ in range(count):
            pos = _skip_value(buf, pos, etype)
        return pos
    raise ValueError(f"unknown GGUF value type {vtype}")


def _kv_entries(buf: bytes):
    """(key, raw bytes of the whole entry) for each metadata entry of a GGUF v3 header in `buf`."""
    if buf[:4] != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version, _n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise ValueError(f"GGUF v{version}: only v3 is handled")
    pos = 24
    for _ in range(n_kv):
        start = pos
        (klen,) = struct.unpack_from("<Q", buf, pos)
        key = buf[pos + 8:pos + 8 + klen].decode("utf-8", "replace")
        pos += 8 + klen
        (vtype,) = struct.unpack_from("<I", buf, pos)
        pos = _skip_value(buf, pos + 4, vtype)
        if pos > len(buf):
            raise struct.error("truncated GGUF metadata")
        yield key, buf[start:pos]


def _read_header_prefix(path: str) -> bytes:
    """The start of a GGUF up to the end of its metadata; tensor info and data follow and are not read."""
    size = 8 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(size)
            try:
                list(_kv_entries(buf))
                return buf
            except struct.error:
                if len(buf) < size:
                    raise
                size *= 4


def vocab_only_gguf(path: str) -> bytes | None:
    """The GGUF at `path` with its metadata only (no tensors, no split.* keys), or None when it has no tokenizer."""
    buf = _read_header_prefix(path)
    kept = [raw for key, raw in _kv_entries(buf) if not key.startswith("split.")]
    if not any(k == "tokenizer.ggml.tokens" for k, _ in _kv_entries(buf)):
        return None
    head = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, len(kept))
    body = head + b"".join(kept)
    return body + b"\0" * (-len(body) % ALIGNMENT)


def vision_sections(mmproj_path, native_paths):
    out = [("vision/mmproj", None, str(mmproj_path), 0, os.path.getsize(mmproj_path))]
    for p in native_paths:
        data = vocab_only_gguf(str(p))
        if data is not None:
            out.append(("vision/text_vocab", data, None, 0, len(data)))
            return out
    raise ValueError("none of the source GGUF files carries the tokenizer metadata the vision sidecar needs")
