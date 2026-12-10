"""Decision SDK encodings, including bounded multi-frame decoding."""
import gzip
import sys
import unittest
import zlib

from serve.decision.transport import BodyError, decode

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd


class Transport(unittest.TestCase):
    def test_encodings_and_size_limits(self):
        raw = b'{"state":"' + b"x" * 100000 + b'"}'
        for coding, pack in (("identity", bytes), ("gzip", gzip.compress), ("x-gzip", gzip.compress),
                             ("deflate", zlib.compress), ("zstd", zstd.compress)):
            body = pack(raw)
            with self.subTest(coding=coding):
                self.assertEqual(decode(body, [coding.upper()], len(raw)), raw)
                with self.assertRaises(BodyError) as got:
                    decode(body, [coding], len(raw) - 1)
                self.assertEqual(got.exception.status, 413)
                with self.assertRaises(BodyError) as got:
                    decode(body, [coding], len(body) - 1)
                self.assertEqual(got.exception.status, 413)

    def test_frames_and_malformed_bodies(self):
        for coding, pack in (("gzip", gzip.compress), ("zstd", zstd.compress)):
            self.assertEqual(decode(pack(b"a") + pack(b"b"), [coding], 100), b"ab")
        for coding, pack in (("gzip", gzip.compress), ("deflate", zlib.compress), ("zstd", zstd.compress)):
            for body in (b"", b"invalid", pack(b"hello")[:-1], pack(b"hello") + b"trailing"):
                with self.subTest(coding=coding, body=body), self.assertRaises(BodyError) as got:
                    decode(body, [coding], 100)
                self.assertEqual(got.exception.status, 400)
        with self.assertRaises(BodyError):
            decode(zlib.compress(b"a") + zlib.compress(b"b"), ["deflate"], 100)

    def test_single_coding(self):
        self.assertEqual(decode(b"{}", [], 10), b"{}")
        for headers in (["br"], [""], ["gzip, zstd"], ["gzip", "zstd"], ["identity", "identity"]):
            with self.subTest(headers=headers), self.assertRaises(BodyError) as got:
                decode(b"{}", headers, 10)
            self.assertEqual(got.exception.status, 415)
