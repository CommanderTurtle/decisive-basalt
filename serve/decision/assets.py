"""System One uploaded assets. Images use layout; inline speech uses the decision text path."""
from __future__ import annotations

import base64
import io
import json
import re
from email.parser import BytesHeaderParser

from serve.decision import speech
from serve.decision.schema import dump, keys, require
from serve.decision.transport import BodyError

BODY_MAX = 32 << 20
IMAGE_MAX = 16 << 20
IMAGES_MAX = 8


def enabled(headers):
    return headers.get("TypeSafe-Danger-Zone-Images", "").strip().lower() == "true"


def multipart(headers):
    return enabled(headers) and headers.get_content_type() == "multipart/form-data"


def request(body, headers):
    """Return a JSON object and its unclaimed image uploads."""
    files = {}
    if headers.get_content_type() == "multipart/form-data":
        require(enabled(headers), "multipart images require TypeSafe-Danger-Zone-Images: true")
        boundary = headers.get_boundary() or ""
        require(re.fullmatch(r"[0-9A-Za-z'()+_,./:=? -]{1,70}", boundary), "invalid multipart boundary")
        delimiter = b"--" + boundary.encode("ascii")
        require(body.startswith(delimiter + b"\r\n"), "missing multipart boundary")
        parts = re.split(b"\r\n" + re.escape(delimiter) + rb"(?=\r\n|--)", body[len(delimiter):],
                         maxsplit=IMAGES_MAX + 2)
        require(2 <= len(parts) <= IMAGES_MAX + 2 and parts.pop() in (b"--", b"--\r\n"),
                "incomplete multipart body or too many files")
        for i, part in enumerate(parts):
            end = part.find(b"\r\n\r\n", 2, 16384)
            require(end > 2, "invalid multipart headers")
            meta = BytesHeaderParser().parsebytes(part[2:end])
            name = meta.get_param("name", header="Content-Disposition")
            require(meta.get_content_disposition() == "form-data" and isinstance(name, str) and name.strip()
                    and name not in files and "Content-Transfer-Encoding" not in meta, "invalid multipart part")
            media = meta.get_content_type() if "Content-Type" in meta else None
            if i == 0:
                require(name == "request" and media == "application/json", "first part must be request JSON")
                body = part[end + 4:]
            else:
                require(name != "request" and media in (None, "application/octet-stream", "image/png",
                                                       "image/jpeg", "image/jpg"), "invalid image part")
                files[name] = part[end + 4:]
    req = json.loads(body or b"{}")
    require(isinstance(req, dict), "send a JSON object")
    if "assets" in req:
        if speech.has_audio(req):
            require(headers.get_content_type() == "application/json", "audio assets require JSON")
        else:
            require(enabled(headers), "assets require TypeSafe-Danger-Zone-Images: true")
        require("images" not in req, "send either assets or images, not both")
    else:
        require(not files, "uploaded images require assets")
    return req, files


def _image(spec, files):
    from PIL import Image

    keys(spec, ("type", "part", "format", "data_base64"), "asset")
    require(spec.get("type", "image") == "image", "assets must be images")
    fmt = spec.get("format")
    if "part" in spec:
        name = spec["part"]
        require(isinstance(name, str) and name in files, "missing or reused image part")
        raw = files.pop(name)
    else:
        data = spec.get("data_base64")
        require(isinstance(data, str) and fmt is not None, "inline image needs format and data_base64")
        raw = base64.b64decode(data, validate=True)
    if len(raw) > IMAGE_MAX:
        raise BodyError(413, "image exceeds 16 MiB")
    require(fmt in (None, "png", "jpg", "jpeg"), "image format must be png, jpg or jpeg")
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as im:
            require(not fmt or im.format == ("PNG" if fmt == "png" else "JPEG"), "image format mismatch")
            require(all(280 <= n <= 1568 for n in im.size), "image dimensions must be 280..1568")
            require(getattr(im, "n_frames", 1) == 1 and im.get_format_mimetype() != "image/apng",
                    "animated images are not supported")
            im.verify()
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("invalid PNG or JPEG image") from exc
    return raw


class Layout:
    """Build the state once. Question-only pictures never enter a sibling's prompt."""

    def __init__(self, body, files):
        assets = body["assets"]
        require("images" not in body and isinstance(assets, dict) and 1 <= len(assets) <= IMAGES_MAX,
                f"send 1..{IMAGES_MAX} assets without images")
        require(all(ref.strip() and len(ref.encode()) <= 1024 for ref in assets), "invalid asset reference")
        files = dict(files or {})
        self.images = {ref: _image(spec, files) for ref, spec in assets.items()}
        require(not files, "unclaimed image part")
        self.pattern = re.compile("|".join(map(re.escape, sorted(assets, key=len, reverse=True))))
        self.used = set()
        self.expanded = 0
        self.count = 0
        self.state = self._compact(("State:\n", *self._parts(body["state"], quoted=False)))
        self.state_count = self.count
        self.turns = {}

    @staticmethod
    def _compact(parts):
        out, text = [], []
        for part in parts:
            if isinstance(part, bytes):
                if text:
                    out.append("".join(text))
                    text.clear()
                out.append(part)
            elif part:
                text.append(part)
        if text:
            out.append("".join(text))
        return tuple(out)

    def _parts(self, value, quoted=True):
        if isinstance(value, (dict, list)):
            mapping = isinstance(value, dict)
            yield "{" if mapping else "["
            for i, (k, v) in enumerate(value.items() if mapping else enumerate(value)):
                if i:
                    yield ","
                if mapping:
                    yield dump(k) + ":"
                yield from self._parts(v)
            yield "}" if mapping else "]"
        elif isinstance(value, str):
            if quoted:
                yield '"'
            start = 0
            for match in self.pattern.finditer(value):
                text = value[start:match.start()]
                yield dump(text)[1:-1] if quoted else text
                ref = match.group()
                self.used.add(ref)
                self.count += 1
                require(self.count <= IMAGES_MAX, f"at most {IMAGES_MAX} images per question including state")
                self.expanded += len(self.images[ref])
                if self.expanded > BODY_MAX:
                    raise BodyError(413, "expanded images exceed 32 MiB")
                yield self.images[ref]
                start = match.end()
            yield dump(value[start:])[1:-1] if quoted else value[start:]
            if quoted:
                yield '"'
        else:
            yield dump(value)

    def question(self, kind, instructions, criteria):
        self.count = self.state_count
        parts = (*self.state, '\n\nQuestion:\n{"type":' + dump(kind) + ',"instructions":',
                 *self._parts(instructions))
        if kind == "box":
            require(self.count, "box needs an image in state or instructions")
            return self._compact(parts)
        return self._compact((*parts, ',"criteria":', *self._parts(criteria), "}"))

    def check(self, text_size):
        require(self.used == self.images.keys(), "unused image reference")
        if self.expanded + text_size > BODY_MAX:
            raise BodyError(413, "expanded request exceeds 32 MiB")

    def groups(self, fields):
        # A native image wave shares its prefix through the last image, not just the same image count.
        groups = {}
        for f in fields:
            parts = self.turns[f.name]
            last = max((i for i, part in enumerate(parts) if isinstance(part, bytes)), default=-1)
            groups.setdefault(parts[:last + 1], []).append(f)
        for prefix, group in groups.items():
            yield tuple(part for part in prefix if isinstance(part, bytes)), group
