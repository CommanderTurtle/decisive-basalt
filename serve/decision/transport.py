"""Bounded request decompression for the decision routes."""
from __future__ import annotations

import sys
import zlib


class BodyError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def decode(body: bytes, encodings: list[str], limit: int) -> bytes:
    if len(encodings) > 1:
        raise BodyError(415, "send one Content-Encoding")
    coding = encodings[0].strip().lower() if encodings else "identity"
    if coding not in ("identity", "gzip", "x-gzip", "deflate", "zstd"):
        raise BodyError(415, "unsupported Content-Encoding")
    if len(body) > limit:
        raise BodyError(413, "the encoded request body exceeds the limit")
    if coding == "identity":
        return body
    if coding == "zstd":
        if sys.version_info >= (3, 14):
            from compression import zstd
        else:
            from backports import zstd
        def factory():
            return zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
        errors = (zstd.ZstdError,)
    else:
        def factory():
            return zlib.decompressobj(15 if coding == "deflate" else 31)
        errors = (zlib.error,)
    result = bytearray()
    try:
        while True:
            decoder = factory()
            while True:
                part = decoder.decompress(body, min(65536, limit - len(result) + 1))
                result.extend(part)
                if len(result) > limit:
                    raise BodyError(413, "the decoded request body exceeds the limit")
                if decoder.eof:
                    body = decoder.unused_data
                    break
                body = b"" if coding == "zstd" else decoder.unconsumed_tail
                if (coding == "zstd" and decoder.needs_input) or (coding != "zstd" and not body):
                    raise BodyError(400, "incomplete compressed request body")
            if not body:
                return bytes(result)
            if coding == "deflate":
                raise BodyError(400, "data after the compressed request body")
    except errors as exc:
        raise BodyError(400, "invalid compressed request body") from exc
