"""The fixed, self-contained Qwen3-ASR file set shared by conversion and serving."""
from __future__ import annotations

import hashlib
import struct
import tempfile
from pathlib import Path

if __package__:
    from .model_file import HEADER_BYTES, ModelFile
else:
    from model_file import HEADER_BYTES, ModelFile

_GRAPHS = {
    "frontend": ("conv_frontend.onnx",),
    "encoder": ("encoder.int8.onnx", "encoder.onnx"),
    "decoder": ("decoder.int8.onnx", "decoder.onnx"),
}
_TOKENIZER = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json")
_CHUNK = 4 << 20


def _layout(has) -> tuple[dict[str, str], list[str]]:
    graphs = {}
    for role, choices in _GRAPHS.items():
        graph = next((name for name in choices if has(name)), None)
        if graph is None:
            raise ValueError(f"missing audio {role}: expected {' or '.join(choices)}")
        graphs[role] = graph
    files = list(graphs.values())
    files.extend(name + ".data" for name in graphs.values() if has(name + ".data"))
    for name in _TOKENIZER:
        if not has(name):
            raise ValueError(f"missing audio file: {name}")
        files.append(name)
    return graphs, files


def _directory(directory: Path) -> tuple[dict[str, str], list[str]]:
    if not directory.is_dir():
        raise ValueError(f"expected an audio model directory: {directory}")
    root = directory.resolve()
    graphs, files = _layout(lambda name: (root / name).exists())
    for name in files:
        path = root / name
        if path.resolve() != path or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"expected a nonempty regular audio file: {path}")
    return graphs, files


def audio_files(directory: Path) -> dict[str, Path]:
    """Paths for the recognizer. Prefer the int8 graphs when both variants are present."""
    graphs, _ = _directory(directory)
    return {key: directory / name for key, name in graphs.items()} | {"tokenizer": directory / "tokenizer"}


def audio_members(directory: Path) -> dict[str, Path]:
    _, files = _directory(directory)
    return {"audio/" + name: directory / name for name in files}


def audio_sections(pack: ModelFile) -> list[str]:
    """Only names from the known layout can become filesystem paths."""
    names = {key.removeprefix("audio/") for key in pack.names() if key.startswith("audio/")}
    if not names:
        return []
    _, files = _layout(names.__contains__)
    if names != set(files):
        raise ValueError(f"unexpected audio sections: {sorted(names.difference(files))}")
    sections = ["audio/" + name for name in files]
    for section in sections:
        offset, size = pack.section(section)
        if offset < HEADER_BYTES or not size or offset + size > Path(pack.path).stat().st_size:
            raise ValueError(f"invalid audio section bounds: {section}")
    return sections


def _verify(stream, size: int, digest: bytes, name: str, dest=None) -> None:
    h = hashlib.sha256()
    while size:
        chunk = stream.read(min(size, _CHUNK))
        if not chunk:
            raise ValueError(f"truncated audio section: {name}")
        if dest is not None:
            dest.write(chunk)
        h.update(chunk)
        size -= len(chunk)
    if h.digest() != digest:
        raise ValueError(f"SHA-256 mismatch: {name}")


def resolve_audio(source: Path, cache_root: Path) -> Path:
    """Accept a local directory or materialize only the pack's audio sections, once per content hash."""
    if source.is_dir():
        audio_files(source)
        return source
    try:
        pack = ModelFile(str(source))
    except struct.error as exc:
        raise ValueError(f"invalid audio pack header: {source}") from exc
    sections = audio_sections(pack)
    if not sections:
        raise ValueError(f"no audio sections in {source}")
    key = hashlib.sha256()
    for name in sections:
        _, size, digest = pack.sections[name]
        key.update(name.encode() + b"\0" + size.to_bytes(8, "little") + digest)
    root = cache_root.resolve() / "audio"
    if root.resolve() != root:
        raise ValueError(f"invalid audio cache root: {root}")
    directory = root / key.hexdigest()
    if not directory.exists():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "model"
            stage.mkdir(mode=0o700)
            (stage / "tokenizer").mkdir()
            for name in sections:
                offset, size = pack.section(name)
                with source.open("rb") as src, (stage / name.removeprefix("audio/")).open("xb") as dest:
                    src.seek(offset)
                    _verify(src, size, pack.sections[name][2], name, dest)
            try:
                stage.rename(directory)
                return directory
            except OSError:
                if not directory.is_dir():
                    raise
                # A concurrent server may have published this same directory.
    if directory.resolve() != directory or set(audio_members(directory)) != set(sections):
        raise ValueError(f"invalid audio cache: {directory}")
    for name in sections:
        path = directory / name.removeprefix("audio/")
        _, size, digest = pack.sections[name]
        if path.stat().st_size != size:
            raise ValueError(f"invalid cached audio size: {path}")
        with path.open("rb") as src:
            _verify(src, size, digest, name)
    return directory
