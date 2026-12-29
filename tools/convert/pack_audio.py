"""Write the optional ASR companion without modifying the language model tensors."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from audio_pack import audio_members, audio_sections
from model_file import ModelWriter


def add_audio(job, a, base=None) -> list[str]:
    """Return the names inherited from BASE. An explicit directory replaces the entire file set."""
    try:
        if getattr(a, "audio", None) is not None:
            for name, path in audio_members(Path(a.audio)).items():
                job.file(name, path)
            return []
        sections = audio_sections(base) if base is not None else []
        for name in sections:
            job.file(name, base.path, *base.section(name))
            if job.w.entries[-1][3] != base.sections[name][2]:
                raise ValueError(f"section {name}: SHA-256 mismatch copying from {base.path}")
        return sections
    except (ValueError, OSError) as exc:
        raise SystemExit(f"convert: {exc}") from exc


def _standalone(a, Job):
    out = Path(a.out)
    if out.exists() and not a.force:
        raise ValueError(f"{out} exists (use --force to overwrite)")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "audio.basalt"
        writer = ModelWriter(str(stage))
        try:
            job = Job(writer)
            add_audio(job, a)
            meta = {"format": "basalt", "version": 1, "name": a.name or a.audio.name,
                    "audio": {"format": "sherpa-onnx-qwen3-asr", "sections": [name for name, _ in job.rows]}}
            job.bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
            writer.close()
        finally:
            writer.f.close()
        if a.force:
            os.replace(stage, out)
        elif os.name == "nt":
            os.rename(stage, out)
        else:
            os.link(stage, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB -> {out}")


def prepare_audio(ap, a, Job) -> bool:
    """Validate before converting a host. Return true when the companion is the entire job."""
    if a.audio is None:
        return False
    try:
        if not a.out or a.requant_dense_q6k:
            ap.error("--audio requires --out and cannot be used for requantization")
        if a.gguf and a.checkpoint:
            ap.error("choose --gguf or --checkpoint, not both")
        if a.checkpoint and not a.sections_from:
            ap.error("--audio with --checkpoint requires --sections-from")
        members = audio_members(a.audio)
        if Path(a.out).resolve() in (p.resolve() for p in members.values()):
            ap.error("--out would overwrite an audio input")
        if a.gguf or a.checkpoint:
            return False
        for key, value in vars(a).items():
            if key not in ("audio", "name", "out", "force") and value != ap.get_default(key):
                ap.error("standalone --audio takes only --out, --name and --force")
        _standalone(a, Job)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    return True
