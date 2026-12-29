"""Write the optional ASR companion without modifying the language model tensors."""
from __future__ import annotations

import json
from pathlib import Path

from audio_pack import audio_members, audio_sections
import model_sections as S


def add_audio(job, a, base=None) -> list[str]:
    """Return the names inherited from BASE. An explicit directory replaces the entire file set."""
    try:
        if getattr(a, "audio", None) is not None:
            for name, path in audio_members(Path(a.audio)).items():
                job.file(name, path)
            return []
        sections = audio_sections(base) if base is not None else []
        for name in sections:
            job.file(name, *base.at(name))
            if not job.dry and job.w.entries[-1][3] != base.sections[name][2]:
                raise ValueError(f"section {name}: SHA-256 mismatch copying from {base.path}")
        return sections
    except (ValueError, OSError) as exc:
        raise SystemExit(f"convert: {exc}") from exc


def _standalone(a, Job):
    out = Path(a.out)
    if out.exists() and not a.force:
        raise ValueError(f"{out} exists (use --force to overwrite)")
    stage, writer = S.stage_pack(out)
    try:
        job = Job(writer)
        add_audio(job, a)
        meta = {"format": "basalt", "version": 2, "name": a.name or a.audio.name,
                "audio": {"format": "sherpa-onnx-qwen3-asr", "sections": [name for name, _ in job.rows]}}
        job.bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
        writer.close()
    except BaseException:
        writer.f.close()
        stage.unlink(missing_ok=True)
        raise
    S.publish_pack(stage, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB -> {out}")


def prepare_audio(ap, a, Job) -> bool:
    """Validate before converting a host. Return true when the companion is the entire job."""
    if a.audio is None:
        return False
    try:
        if not a.out or a.requant_dense_q6k or a.splice or a.verify or a.into or a.exl3:
            ap.error("--audio takes --out, optionally with --gguf or --checkpoint")
        if a.gguf and a.checkpoint:
            ap.error("choose --gguf or --checkpoint, not both")
        members = audio_members(a.audio)
        if Path(a.out).resolve() in (p.resolve() for p in members.values()):
            ap.error("--out would overwrite an audio input")
        if a.gguf or a.checkpoint:
            return False
        for key, value in vars(a).items():
            if key not in ("audio", "name", "out", "force", "max_part_gb") and value != ap.get_default(key):
                ap.error("standalone --audio takes only --out, --name, --max-part-gb and --force")
        _standalone(a, Job)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    return True
