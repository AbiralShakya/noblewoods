"""Quantize real and synthetic samples for Gemmini gate-level switching."""

import numpy as np


def bf16_bits_from_f32(x: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = ((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where((raw & 0x7FFFFFFF) > 0x7F800000, np.uint16(0xFFFF), rounded)


def quantize(fmt: str, w_f32: np.ndarray, w_bf16_bits: np.ndarray, x_f32: np.ndarray):
    """Full-matrix quantization; returns (w_codes[out,in], x_codes[tokens,in])."""
    if fmt == "int8":
        sw = np.abs(w_f32).max(axis=1, keepdims=True) / 127.0
        sx = np.abs(x_f32).max(axis=1, keepdims=True) / 127.0
        sw = np.where(sw == 0, 1, sw)
        sx = np.where(sx == 0, 1, sx)
        wq = np.clip(np.rint(w_f32 / sw), -127, 127).astype(np.int64) & 0xFF
        xq = np.clip(np.rint(x_f32 / sx), -127, 127).astype(np.int64) & 0xFF
        return wq, xq
    if fmt == "bf16":
        return w_bf16_bits.astype(np.int64), bf16_bits_from_f32(x_f32).astype(np.int64)
    raise ValueError(fmt)


def random_codes(fmt: str, rng: np.random.Generator, shape) -> np.ndarray:
    if fmt == "int8":
        return rng.integers(0, 256, size=shape, dtype=np.int64)
    u = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
    if fmt == "bf16":
        return bf16_bits_from_f32(u).astype(np.int64)
    raise ValueError(fmt)
