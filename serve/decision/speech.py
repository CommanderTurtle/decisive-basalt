"""Resolve request-local speech references into ordinary decision input text."""
from __future__ import annotations

import re
from collections import Counter

from serve import audio_input
from serve.decision.schema import TEXT_MAX, dump, require
from serve.decision.transport import BodyError

_REF = re.compile(r"@[A-Za-z0-9_.-]{1,128}")


def has_audio(body):
    assets = body.get("assets")
    return isinstance(assets, dict) and any(isinstance(a, dict) and a.get("type") == "audio"
                                            for a in assets.values())


def _map(body, slot, replace):
    """Only data values are eligible. Never scan labels, prompts, keys or the replacement itself."""
    def visit(value):
        if isinstance(value, str):
            return replace(value)
        if isinstance(value, list):
            return [visit(v) for v in value]
        if isinstance(value, dict):
            return {k: visit(v) for k, v in value.items()}
        return value

    result = {**body, slot: visit(body[slot])}
    if slot == "items" and "state" in body:
        state = result["state"] = body["state"].copy()
        for key in ("intent", "task"):
            if isinstance(state.get(key), str):
                state[key] = replace(state[key])
    return result


def resolve(body, slot, validate, svc, control, check_audio, limit=TEXT_MAX):
    """Validate before ASR. The caller parses the expanded request with its normal text limits."""
    control.check()
    body = body.copy()
    assets = body.pop("assets")
    require(isinstance(assets, dict) and assets, "send a nonempty audio assets object")
    if len(assets) > audio_input.CLIPS_MAX:
        raise BodyError(413, f"at most {audio_input.CLIPS_MAX} audio clips per request")
    require(all(isinstance(ref, str) and _REF.fullmatch(ref) for ref in assets), "expected @name audio references")
    require("images" not in body, "audio assets cannot include images")
    counts = Counter()

    def count(value):
        if value in assets:
            counts[value] += 1
        elif _REF.fullmatch(value):
            raise ValueError("missing audio asset")
        return value

    try:
        validate(body)
        _map(body, slot, count)
    except RecursionError:
        raise ValueError("audio input nesting is too deep") from None
    require(counts.keys() == assets.keys(), "unused audio reference")
    audio = getattr(svc, "audio", None)
    require(audio is not None, "this model has no speech projector")
    clips, remaining = {}, audio_input.AUDIO_BYTES
    for ref, spec in assets.items():
        require(isinstance(spec, dict) and spec.keys() == {"type", "format", "data_base64"}
                and spec["type"] == "audio", "expected inline audio assets only")
        raw = audio_input.upload_clip({"format": spec["format"], "data": spec["data_base64"]}, remaining)
        clips[ref] = raw
        remaining -= len(raw)

    texts = {}
    # Spotlight bounds the whole JSON body. Jev bounds the expanded text fields instead.
    if slot == "items":
        limit -= len(dump(body).encode())

    def check():
        control.check()
        if check_audio is not None:
            check_audio()

    for ref, raw in clips.items():
        check()
        text = audio_input.transcription(audio, raw, check)["text"]
        control.check()
        require(text.strip(), "audio asset produced no speech")
        size = len(dump(text).encode()) - 2 - len(ref) if slot == "items" else len(text.encode())
        limit -= counts[ref] * size
        texts[ref] = text
    if limit < 0:
        raise BodyError(413, "expanded speech exceeds the request limit")
    return _map(body, slot, lambda s: texts.get(s, s))
