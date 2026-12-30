"""Adapt a Qwen4 pack for HC8 without a source checkpoint.

    python3 tools/convert/convert.py --legacy-pack --into PACK.basalt --undo-dir DIR

Restore missing dense and MTP hyper-connection matrices from E4M3FN codes and BF16 row scales.
Build HC8 from the same BF16 rows used when repacking, and preserve the upstream DFlash 2 layout.
The original FP8 section stays on disk; --roll-back restores the original metadata and dense sections.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys

import numpy as np

import hc8 as H
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from convert_job import check_drafter_source  # noqa: E402
from model_file import ENTRY, HEADER, ModelFile, Stream, append_sections, undo_append, undo_state  # noqa: E402

E4M3 = S.fp8_e4m3_table()
TYPE_Q8_0 = 8


def _restore_dense(m: ModelFile, meta: dict, updates: dict, die) -> tuple[bytes, bytes | None]:
    """Restore missing BF16 rows, including the MTP matrices --sections-from copies."""
    kv = meta["gguf_kv"]
    layers = int(kv.get("qwen4exp.block_count", 0))
    dim = int(kv.get("qwen4exp.hyper_connection.count", 0)) * int(kv.get("qwen4exp.embedding_length", 0))
    lr = int(kv.get("qwen4exp.hyper_connection.low_rank", 0))
    if min(layers, dim, lr) <= 0:
        die("legacy-pack: invalid qwen4exp hyper-connection geometry")
    if "hc_fp8" not in m.sections or not meta.get("hc_fp8"):
        die("legacy-pack: no hc_fp8 section to take the down/up matrices from")
    fp8 = (meta.get("hc_fp8") or {}).get("tensors") or {}
    raw = m.read("hc_fp8")

    def append_matrix(section, tail, align, name, r, c):
        t = fp8.get(name) or fp8.get(name.removeprefix("mtp."))
        if not t or (t["rows"], t["cols"]) != (r, c):
            die(f"legacy-pack: hc_fp8 lacks a {r} x {c} matrix for {name}")
        codes = np.frombuffer(raw, np.uint8, count=r * c, offset=int(t["codes"])).reshape(r, c)
        sc = np.frombuffer(raw, "<u2", count=r, offset=int(t["scales"]))
        scale = (sc.astype(np.uint32) << 16).view(np.float32)
        data = S.bf16_bytes(E4M3[codes] * scale[:, None], "F32")
        start = m.section(section)[1]
        tail.extend(b"\0" * (-(start + len(tail)) % align))
        off = start + len(tail)
        tail.extend(data)
        return off, len(data)

    shapes = (("down", lr, dim), ("up", dim, lr))
    dense_index = m.read("dense.index")
    text = dense_index.decode()
    header = re.search(r"# align (\d+) pool (\d+) tensors (\d+)", text)
    if not header or not int(header[1]):
        die("legacy-pack: dense.index has no valid align/pool header")
    align, pool = int(header[1]), int(header[2])
    rows = H._dense_rows(text)
    names = [f"blk.{i}.hc_{p}_" for i in range(layers) for p in ("attn", "ffn")]
    for pre in names:
        if pre + "inject.weight" not in rows:
            die(f"legacy-pack: dense.index lacks {pre}inject.weight")
    tail = bytearray()
    extra = []
    for pre in [*names, "output_hc_"]:
        for suffix, r, c in shapes:
            key = pre + suffix + ".weight"
            if key in rows:
                continue
            off, size = append_matrix("dense", tail, align, key, r, c)
            pool += -pool % align
            extra.append(f"{key} 0 4 {off} {size} {pool} {size} {c} {r} 0 0 1 0 0 0 0 0 0 0")
            pool += size
    if extra:
        text = text[:header.start()] + f"# align {align} pool {pool} tensors {len(rows) + len(extra)}" + text[header.end():]
        updates["dense.index"] = dense_index = (text.rstrip() + "\n" + "\n".join(extra) + "\n").encode()
        updates["dense"] = m.read("dense") + tail

    mtp_index = None
    if "mtp/dense.index" in m.sections:
        mtp_index = m.read("mtp/dense.index")
        rows = H._dense_rows(mtp_index.decode())
        tail = bytearray()
        extra = []
        for pre in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):
            for suffix, r, c in shapes:
                key = f"{pre}.input_mix_weight_{suffix}.weight"
                if key in rows:
                    continue
                off, size = append_matrix("mtp/dense", tail, 256, "mtp." + key, r, c)
                extra.append(f"{key} bf16 {r} {c} {off} {size}")
        if extra:
            updates["mtp/dense"] = m.read("mtp/dense") + tail
            updates["mtp/dense.index"] = mtp_index = mtp_index.rstrip() + b"\n" + ("\n".join(extra) + "\n").encode()
            dense_info = (meta.get("mtp") or {}).get("dense")
            if isinstance(dense_info, dict) and "sha256" in dense_info:
                dense_info["sha256"] = hashlib.sha256(updates["mtp/dense"]).hexdigest()

    return dense_index, mtp_index


def _restore_hc(m: ModelFile, meta: dict, updates: dict, die) -> None:
    dense_index, mtp_index = _restore_dense(m, meta, updates, die)
    with open(m.path, "rb") as f:
        def read(section, offset, size):
            start, length = m.section(section)
            if section in updates:
                length = len(updates[section])
            if offset < 0 or size < 0 or offset + size > length:
                die(f"legacy-pack: index runs past {section}")
            if section in updates:
                return updates[section][offset:offset + size]
            f.seek(start + offset)
            return f.read(size)

        updates["hc8"] = H.section(read, dense_index, mtp_index)
    # The loader selects FP8 by this record, even on a pack with a complete HC8 table.
    del meta["hc_fp8"]


def _gguf_extra_section(m: ModelFile, meta: dict, die):
    """Stream row-scaled int8 projections into GGUF Q8_0 without expanding the entire head in memory."""
    additions, plan = {}, []
    total = 0
    dense = meta.get("dense_i8") or {}
    sections = [(name, "dense_i8", rec, dense.get("scale", "fp32"))
                for name, rec in (dense.get("tensors") or {}).items()]
    if meta.get("head_i8"):
        sections.append(("output.weight", "head_i8", meta["head_i8"], "fp32"))
    for name, section, rec, scale in sections:
        start, length = m.section(section)
        cols, rows = int(rec["in"]), int(rec["out"])
        codes, scales = int(rec.get("offset", 0)), int(rec["scales_offset"])
        dtype = {"fp16": "<f2", "fp32": "<f4"}.get(scale)
        if (not dtype or cols % 32 or min(rows, cols) <= 0 or min(codes, scales) < 0 or
                codes + rows * cols > length or scales + rows * np.dtype(dtype).itemsize > length):
            die(f"legacy-pack: invalid {section} layout for {name}")
        size = rows * (cols // 32) * 34
        additions[name] = {"type": "Q8_0", "type_id": TYPE_Q8_0, "shape": [cols, rows],
                           "bytes": size, "offset": total, "section": "gguf_extra"}
        pad = -size % 256
        plan.append((start + codes, start + scales, rows, cols, dtype, pad))
        total += size + pad

    def chunks():
        with open(m.path, "rb") as src:
            for codes, scales, rows, cols, dtype, pad in plan:
                src.seek(scales)
                scale = np.fromfile(src, dtype, count=rows).astype(np.float32)
                src.seek(codes)
                step = max(1, (1 << 22) // cols)
                for i in range(0, rows, step):
                    count = min(rows - i, step)
                    block = np.fromfile(src, np.int8, count=count * cols).reshape(count, cols)
                    yield S.q8_0(block.astype(np.float32) * scale[i:i + count, None])
                if pad:
                    yield b"\0" * pad

    return (Stream(total, chunks()) if plan else None), additions


def add_legacy_pack(a, die) -> None:
    """Backfill the Qwen4 HC8 and Q8_0 copies without changing any drafter metadata or bytes for DFlash 2."""
    pack = pathlib.Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack), one_file=True)
    meta = json.loads(m.read("meta"))
    arch = (meta.get("gguf_kv") or {}).get("general.architecture")
    if arch != "qwen4exp":
        die(f"{pack}: --legacy-pack supports qwen4exp packs (got {arch!r})")
    if "dense.index" in m.sections:
        rows = H._dense_rows(m.read("dense.index").decode())
        if any(int(f[3]) + int(f[4]) > m.section("dense")[1] for n, f in rows.items()
               if ".hc_" in n or n.startswith("output_hc_")):
            die(f"{pack}: an earlier --legacy-pack left an out-of-bounds index; restore it with --roll-back")
    check_drafter_source(m, meta, die)
    updates = {}
    if "hc8" not in m.sections or meta.get("hc_fp8"):
        _restore_hc(m, meta, updates, die)
    if "gguf_extra" not in m.sections:
        blob, additions = _gguf_extra_section(m, meta, die)
        if blob:
            meta.setdefault("tensors", {}).update(additions)
            updates["gguf_extra"] = blob
    if updates:
        if pathlib.Path(a.undo_dir).exists():
            die(f"{a.undo_dir} holds the undo state of another change; name a new directory")
        replaced = tuple(k for k in updates if k in m.sections)
        encoded = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        append_sections(str(pack), updates, encoded, a.undo_dir, replace=replaced)
        print(f"legacy-pack: updated {', '.join(updates)}")
        m = ModelFile(str(pack))
    if not all(m.verify(n) for n in m.names()):
        die(f"{pack}: section verification failed after adaptation")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections, all sha256 ok")


# The sections in the order they are added, each with its folder under the undo directory.
STEPS = (("hc8", "hc8"), ("gguf_extra", "gguf_extra"), ("dflash2/data", "dflash2"))
INDEXES = ("dense.index", "mtp/dense.index")


def _saved_index(undo_dir: pathlib.Path, section: str) -> pathlib.Path:
    return undo_dir / (section.replace("/", "_") + ".orig")


def _restore_index(pack: str, section: str, old: bytes) -> None:
    """Puts back an index that an earlier version rewrote in place, with its entry in the header table."""
    m = ModelFile(pack, one_file=True)
    off, size = m.section(section)
    end = min((o for o, _, _ in m.sections.values() if o > off), default=off + len(old))   # up to there a gap
    entry = ENTRY.pack(section.encode(), off, len(old), hashlib.sha256(old).digest(), 0, b"\0" * 15)
    with open(pack, "r+b") as f:
        f.seek(off)
        f.write(old + b"\0" * (end - off - len(old)))
        f.flush()
        os.fsync(f.fileno())
        f.seek(HEADER.size + m.names().index(section) * ENTRY.size)
        f.write(entry)
        f.flush()
        os.fsync(f.fileno())


def is_undo_dir(undo_dir: str) -> bool:
    """Whether --legacy-pack made this undo directory."""
    d = pathlib.Path(undo_dir)
    return not (d / "header.bin").exists() and (
        any((d / sub).exists() or _digest_file(d, sub).exists() for _, sub in STEPS)
        or any(_saved_index(d, s).exists() for s in INDEXES))


def _digest_file(undo_dir: pathlib.Path, sub: str) -> pathlib.Path:
    return undo_dir / (sub + ".sha256")


def undo_legacy_pack(pack: str, undo_dir: str) -> None:
    """Restores the pack --legacy-pack changed, bit for bit: the indexes first, then the sections, last one first.
    Everything is compared before the first write, so another pack, one with a section added since, or a damaged undo
    directory leaves it as it is. (Earlier versions kept no hashes. With their directories, or with every hash file gone,
    a later section or meta in the place of the last step's is taken for it, and a missing first step or a small damage
    to a saved header is not noticed.)"""
    d = pathlib.Path(undo_dir)
    m = ModelFile(pack, one_file=True)
    cur = m.sections
    if "meta" not in cur:
        raise ValueError(f"{pack}: has no meta section")
    digest = {}   # section: the hashes of it, of the meta written with it and of the header before it
    for name, sub in STEPS:
        f = _digest_file(d, sub)
        if f.exists():
            got = f.read_bytes()
            digest[name] = got[:32], got[32:64], got[64:]
            if name in cur and not (d / sub).exists():
                raise ValueError(f"{undo_dir}: the state of the step {sub} is missing, or another run added {name} since; "
                                 "undo that one first")
    kept = [(name, d / sub) for name, sub in STEPS if (d / sub).exists()]
    for name, sub in kept:
        if digest and name not in digest:   # earlier versions kept a hash for no step
            raise ValueError(f"{sub}.sha256 is missing")
    steps = []   # (section, its undo directory, the file's bytes and sections before it)
    for i, (name, sub) in enumerate(kept):
        try:
            head, _, *state = undo_state(str(sub))
            if name in digest and hashlib.sha256(head).digest() != digest[name][2]:
                raise ValueError(f"{sub}: header.bin or its hash is damaged")
            steps.append((name, sub, *state))
        except (ValueError, OSError):
            # append_section keeps its state before it touches the pack: only the last step can have stopped there
            if i + 1 < len(kept) or name in cur:
                raise
    if not steps:
        if any(_saved_index(d, s).exists() for s in INDEXES):
            raise ValueError(f"{undo_dir}: holds only the indexes of a run that added no section; copy its .orig files into "
                             "the undo directory of the run before it, and use that one")
        raise ValueError(f"{undo_dir}: holds no finished step of --legacy-pack, which changed nothing")
    first = steps[0][3]

    def rest(table, *but):
        return {k: v for k, v in table.items() if k != "meta" and k not in but}

    def follows(after, step, *but):   # whether `after` is the table that adding step's section left
        name, _, size, table = step
        return (name in after and name not in table and after["meta"][0] >= size
                and rest(after, *but) == {**rest(table, *but), name: after[name]})

    for step, (_, sub, _, after) in zip(steps, steps[1:]):
        if not follows(after, step):
            raise ValueError(f"{undo_dir}: the state of a step before {sub.name} is missing")
        if step[0] in digest and digest[step[0]][:2] != (after[step[0]][2], after["meta"][2]):
            raise ValueError(f"{step[1]}.sha256 is damaged")
    # the last step the pack still holds; none after an undo that was cut short at its end: the first is repeated
    held = [i for i, step in enumerate(steps) if follows(cur, step, *INDEXES)
            and (i + 1 == len(steps) or all(cur[k] == steps[i + 1][3][k] for k in (step[0], "meta")))
            and (step[0] not in digest or digest[step[0]][:2] == (cur[step[0]][2], cur["meta"][2]))]
    if not held and (rest(cur, *INDEXES) != rest(first, *INDEXES) or cur["meta"] != first["meta"]):
        raise ValueError(f"{pack}: does not match {undo_dir}, or a section was added since; undo that one first")
    todo = steps[:max(held, default=0) + 1]
    if os.path.getsize(pack) < todo[-1][2]:
        raise ValueError(f"{pack}: shorter than {undo_dir} says")
    indexes = []
    for section in INDEXES:
        now, was, saved = cur.get(section), first.get(section), _saved_index(d, section)
        old = saved.read_bytes() if saved.exists() else None
        if (old is not None and now is not None and was is not None and now[0] == was[0]
                and was[1:] == (len(old), hashlib.sha256(old).digest())):
            indexes.append((section, old))
        elif now != was or (now is not None and not m.verify(section)):   # else never rewritten: a .orig cut short comes before
            raise ValueError(f"{pack}: does not match {undo_dir} ({section}); if --legacy-pack ran again with another "
                             f"directory, copy its {saved.name} here")
    for section, old in indexes:
        _restore_index(pack, section, old)
    for _, sub, *_ in reversed(todo):
        undo_append(pack, str(sub))
