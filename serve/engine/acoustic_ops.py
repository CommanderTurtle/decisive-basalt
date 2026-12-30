"""Single-clip forward pass through the frozen audio tower and the trained CTC projection."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@lru_cache(maxsize=1)
def _mel_filters():
    # Slaney's piecewise scale, unit-area triangles between 0 and 8 kHz.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, 130)
    hz = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp((mel - 15) * step))
    bins = np.fft.rfftfreq(400, 1 / 16000)[:, None]
    slopes = (bins - hz[:-1]) / np.diff(hz)
    triangles = np.maximum(0, np.minimum(slopes[:, :-1], 1 - slopes[:, 1:]))
    return (triangles * (2 / (hz[2:] - hz[:-2]))).astype(np.float32)


def _log_mel(samples):
    centered = np.pad(samples, 200, mode="reflect")
    frames = sliding_window_view(centered, 400)[::160][:-1]
    spectrum = np.fft.rfft(frames * np.hanning(401)[:-1].astype(np.float32))
    energy = np.square(np.abs(spectrum)).astype(np.float32, copy=False) @ _mel_filters()
    values = np.log10(np.maximum(energy, 1e-10))
    return (np.maximum(values, values.max() - 8) + 4) * .25


def _float(value):
    if value.dtype == np.uint16:
        return np.left_shift(value, 16, dtype=np.uint32).view(np.float32)
    return value.astype(np.float32, copy=False)


def _linear(x, tensors, prefix, *, bias=True):
    out = x @ _float(tensors[prefix + ".weight"]).T
    if bias:
        out += _float(tensors[prefix + ".bias"])
    return out


def _norm(x, tensors, prefix):
    centered = x - x.mean(axis=-1, keepdims=True)
    centered /= np.sqrt(np.square(centered).mean(axis=-1, keepdims=True) + 1e-5)
    return centered * _float(tensors[prefix + ".weight"]) + _float(tensors[prefix + ".bias"])


def _gelu(x):
    # GELU(x) = max(0, x) - |x| Phi(-|x|); Abramowitz & Stegun 26.2.17.
    a = np.abs(x)
    t = 1 / (1 + .2316419 * a)
    p = ((((1.330274429 * t - 1.821255978) * t + 1.781477937) * t - .356563782) * t + .319381530) * t
    return np.maximum(0, x) - a * np.exp(-.5 * np.square(a)) * .3989422804 * p


def _conv(x, weight, bias):
    """Stride-two, pad-one convolution. Fold the output positions into a single BLAS product."""
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    patches = sliding_window_view(padded, (3, 3), axis=(2, 3))[:, :, ::2, ::2]
    b, _, f, t = patches.shape[:4]
    rows = patches.transpose(0, 2, 3, 1, 4, 5).reshape(b * f * t, -1)
    out = rows @ weight.reshape(len(weight), -1).T
    out += bias
    return _gelu(out).reshape(b, f, t, -1).transpose(0, 3, 1, 2)


def _frontend(features, tensors):
    # The strided convolutions and sinusoids restart at each 100-mel boundary.
    n = len(features)
    width = min(n, 100)
    padded = np.pad(features, ((0, -n % width), (0, 0)))
    chunks = padded.reshape(-1, width, 128).transpose(0, 2, 1)[:, None]
    filters = [(_float(tensors[f"tower.conv2d{i}.weight"]), _float(tensors[f"tower.conv2d{i}.bias"]))
               for i in (1, 2, 3)]
    rows = []
    for start in range(0, len(chunks), 2):
        x = chunks[start:start + 2]
        for weight, bias in filters:
            x = _conv(x, weight, bias)
        rows.append(x.transpose(0, 3, 1, 2).reshape(len(x), x.shape[3], -1))
    hidden = _linear(np.concatenate(rows), tensors, "tower.conv_out", bias=False)
    _, length, channels = hidden.shape
    rates = np.exp(np.linspace(0, -np.log(10000), channels // 2, dtype=np.float32))
    phases = np.arange(length, dtype=np.float32)[:, None] * rates
    hidden += np.concatenate([np.sin(phases), np.cos(phases)], axis=1)
    count = 13 * (n // 100) + (n % 100 + 7) // 8
    return hidden.reshape(-1, channels)[:count]


def _attention(q, k, v, *, window):
    n, width = q.shape
    q, k, v = (part.reshape(n, width // 64, 64).transpose(1, 0, 2) for part in (q, k, v))
    out = np.empty((n, width), dtype=np.float32)
    for start in range(0, n, window):
        block = slice(start, start + window)
        scores = q[:, block] @ k[:, block].transpose(0, 2, 1) * .125
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        context = scores @ v[:, block]
        out[block] = context.transpose(1, 0, 2).reshape(-1, width)
    return out


def _encode(x, tensors):
    for i in range(24):
        layer = f"tower.layers.{i}."
        norm = _norm(x, tensors, layer + "self_attn_layer_norm")
        attn = layer + "self_attn."
        projections = [_linear(norm, tensors, attn + p + "_proj") for p in "qkv"]
        x = x + _linear(_attention(*projections, window=104), tensors, attn + "out_proj")
        norm = _norm(x, tensors, layer + "final_layer_norm")
        x += _linear(_gelu(_linear(norm, tensors, layer + "fc1")), tensors, layer + "fc2")
    x = _norm(x, tensors, "tower.ln_post")
    return _linear(_gelu(_linear(x, tensors, "tower.proj1")), tensors, "tower.proj2")


def _head(x, tensors):
    for proj in ("head.linear1", "head.linear2"):
        x = _gelu(_linear(x, tensors, proj))
    for i in range(5):
        layer = f"head.blocks.{i}."
        projections = [_linear(x, tensors, layer + "linear_" + p) for p in "qkv"]
        x += _linear(_attention(*projections, window=len(x)), tensors, layer + "linear_o")
        x = _norm(x, tensors, layer + "norm1")
        x += _linear(_gelu(_linear(x, tensors, layer + "ffn_w1")), tensors, layer + "ffn_w2")
        x = _norm(x, tensors, layer + "norm2")
    return _linear(_norm(x, tensors, "head.layer_norm"), tensors, "head.ctc_lo")


def forward(samples, tensors):
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or not 160 <= audio.size <= 480000 or not np.isfinite(audio).all():
        raise ValueError("expected 10 ms to 30 seconds of mono, finite 16 kHz audio")
    hidden = _frontend(_log_mel(audio), tensors)
    out = _head(_encode(hidden, tensors), tensors)
    if not np.isfinite(out).all():
        raise ValueError("non-finite speech logits")
    return out
