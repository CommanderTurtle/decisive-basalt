"""Numerics and chunk boundaries of the local acoustic encoder and CTC head."""
import math
import unittest

import numpy as np

from serve.engine.acoustic import logits, shapes
from serve.engine.acoustic_ops import _attention, _conv, _float, _frontend, _gelu, _head, _log_mel, _norm


def gelu(x):
    return x * math.erfc(-x / math.sqrt(2)) * .5


class Acoustic(unittest.TestCase):
    def test_release_geometry(self):
        dims = shapes()
        self.assertEqual(len(dims), 397 + 88)
        self.assertEqual(dims["tower.conv_out.weight"], (1024, 16 * 480))
        self.assertEqual(dims["tower.layers.23.fc1.weight"], (4096, 1024))
        self.assertEqual(dims["head.linear1.weight"][1], dims["tower.proj2.weight"][0])
        self.assertEqual(dims["head.blocks.4.ffn_w2.weight"], (512, 128))
        self.assertEqual(dims["head.ctc_lo.weight"], (72468, 512))
        self.assertEqual(sum(math.prod(v) for k, v in dims.items() if k.startswith("head.")), 48344468)

    def test_invalid_inputs_before_tensors(self):
        for samples in (np.zeros((1600, 2)), np.zeros(159), np.zeros(480001), np.full(1600, np.nan)):
            with self.assertRaisesRegex(ValueError, "16 kHz"):
                logits(samples, {})

    def test_mel_silence_and_tones(self):
        silence = _log_mel(np.zeros(1600, np.float32))
        self.assertEqual(silence.shape, (10, 128))
        np.testing.assert_array_equal(silence, -1.5)
        for hz, peak in ((400, 16), (1500, 58)):
            tone = np.sin(2 * np.pi * hz * np.arange(16073) / 16000).astype(np.float32)
            features = _log_mel(tone)
            self.assertEqual(features.shape, (100, 128))
            np.testing.assert_array_equal(features[2:-2].argmax(axis=1), peak)
            self.assertAlmostEqual(float(np.ptp(features)), 2., places=5)

    def test_precision_and_activation(self):
        bits = np.array([0, 0x3f80, 0xbe80, 0xc200], dtype=np.uint16)
        np.testing.assert_array_equal(_float(bits), [0, 1, -.25, -32])
        x = np.linspace(-8, 8, 2001, dtype=np.float32)
        np.testing.assert_allclose(_gelu(x), [gelu(float(v)) for v in x], atol=5e-7, rtol=0)
        z = x[:12].reshape(3, 4)
        w = {"n.weight": np.array([1., -2., 3., -4.], dtype=np.float32),
             "n.bias": np.array([.25, -.5, .75, -1.], dtype=np.float32)}
        ref = (z - z.mean(axis=1, dtype=float, keepdims=True)) / np.sqrt(z.var(axis=1, dtype=float, keepdims=True) + 1e-5)
        np.testing.assert_allclose(_norm(z, w, "n"), ref * w["n.weight"] + w["n.bias"], atol=3e-4, rtol=0)

    def test_stride_and_channel_order(self):
        rng = np.random.default_rng(37)
        x = rng.standard_normal((2, 3, 5, 6), dtype=np.float32)
        weights = rng.standard_normal((4, 3, 3, 3), dtype=np.float32)
        bias = rng.standard_normal(4, dtype=np.float32)
        padded = np.pad(x.astype(float), ((0, 0), (0, 0), (1, 1), (1, 1)))
        expected = np.empty((2, 4, 3, 3))
        for b, c, f, t in np.ndindex(expected.shape):
            patch = padded[b, :, 2 * f:2 * f + 3, 2 * t:2 * t + 3]
            expected[b, c, f, t] = gelu(np.sum(patch * weights[c]) + bias[c])
        np.testing.assert_allclose(_conv(x, weights, bias), expected, atol=3e-6, rtol=1e-6)

    def test_each_second_resets_positions_and_short_tail(self):
        weights = {"tower.conv_out.weight": np.zeros((4, 16), dtype=np.float32)}
        for i in (1, 2, 3):
            weights[f"tower.conv2d{i}.weight"] = np.zeros((1, 1, 3, 3), dtype=np.float32)
            weights[f"tower.conv2d{i}.bias"] = np.zeros(1, dtype=np.float32)
        for frames, count in ((1, 1), (8, 1), (9, 2), (100, 13), (101, 14), (199, 26), (209, 28)):
            hidden = _frontend(np.zeros((frames, 128), np.float32), weights)
            self.assertEqual(hidden.shape, (count, 4))
            np.testing.assert_array_equal(hidden[::13], np.tile([0, 0, 1, 1], (len(hidden[::13]), 1)))

    def test_attention_respects_acoustic_windows(self):
        rng = np.random.default_rng(53)
        q, k, v = rng.normal(size=(3, 127, 128)).astype(np.float32)
        result = _attention(q, k, v, window=104)
        for start, stop in ((0, 104), (104, 127)):
            for cols in (slice(64), slice(64, 128)):
                scores = q[start:stop, cols].astype(float) @ k[start:stop, cols].T / math.sqrt(64)
                prob = np.exp(scores)
                ref = (prob / prob.sum(axis=1, keepdims=True)) @ v[start:stop, cols]
                np.testing.assert_allclose(result[start:stop, cols], ref, atol=1e-6, rtol=1e-6)
        self.assertFalse(np.allclose(result, _attention(q, k, v, window=len(q))))

    def test_head_uses_global_attention_and_both_post_norms(self):
        tensors = {}
        for k, dims in shapes().items():
            if not k.startswith("head."):
                continue
            dims = tuple(64 if n != 72468 else 3 for n in dims)
            tensors[k] = np.zeros(dims, dtype=np.float32)
            if k.endswith(".weight"):
                if len(dims) == 2 and "ffn" not in k and "linear_q" not in k and "linear_k" not in k:
                    np.fill_diagonal(tensors[k], 1.)
                elif len(dims) == 1:
                    tensors[k].fill(1.)
        x = np.zeros((105, 64), dtype=np.float32)
        x[-1, 0] = 3.
        scores = _head(x, tensors)
        self.assertEqual(scores.shape, (105, 3))
        self.assertAlmostEqual(float(scores[0, 0]), math.sqrt(63), places=4)
        self.assertAlmostEqual(float(scores[0, 1]), -1 / math.sqrt(63), places=4)
