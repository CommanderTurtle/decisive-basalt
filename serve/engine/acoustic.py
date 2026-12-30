"""Acoustic tensor contract shared by the packer and the single-clip forward pass."""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    import numpy as np


def logits(samples: np.ndarray, tensors: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return per-frame unnormalized CTC scores from mono, 16 kHz float32 samples."""
    from .acoustic_ops import forward
    return forward(samples, tensors)


def shapes() -> dict[str, tuple[int, ...]]:
    """Tensor dimensions in safetensors order, including the trained CTC head."""
    tensors = {"tower.conv_out.weight": (1024, 480 * 16)}

    def pair(key, rows, *dims):
        tensors[key + ".weight"] = (rows, *dims)
        tensors[key + ".bias"] = (rows,)

    for layer in (1, 2, 3):
        pair(f"tower.conv2d{layer}", 480, 1 if layer == 1 else 480, 3, 3)
    for i in range(24):
        prefix = f"tower.layers.{i}."
        for proj in ("q", "k", "v", "out"):
            pair(prefix + f"self_attn.{proj}_proj", 1024, 1024)
        pair(prefix + "self_attn_layer_norm", 1024)
        pair(prefix + "final_layer_norm", 1024)
        pair(prefix + "fc1", 4096, 1024)
        pair(prefix + "fc2", 1024, 4096)
    pair("tower.ln_post", 1024)
    pair("tower.proj1", 1024, 1024)
    pair("tower.proj2", 2048, 1024)
    pair("head.linear1", 2048, 2048)
    pair("head.linear2", 512, 2048)
    for i in range(5):
        prefix = f"head.blocks.{i}."
        for proj in ("q", "k", "v", "o"):
            pair(prefix + "linear_" + proj, 512, 512)
        pair(prefix + "norm1", 512)
        pair(prefix + "norm2", 512)
        pair(prefix + "ffn_w1", 128, 512)
        pair(prefix + "ffn_w2", 512, 128)
    pair("head.layer_norm", 512)
    pair("head.ctc_lo", 72468, 512)
    return tensors
