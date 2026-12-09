"""Row-wise integer, ternary and binary quantisers plus exact bit packing (NumPy).

Status: implemented and tested (round trips, scale reconstruction, byte counts).
Every quantiser returns integer codes and FP16 per-row scales; dequantisation is codes * scale.
"""
from __future__ import annotations

import numpy as np

SCALE_DTYPE = np.float16


def qmax(bits: int) -> int:
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"unsupported integer width {bits}")
    return (1 << (bits - 1)) - 1


def quant_int_rows(W: np.ndarray, bits: int):
    """Symmetric per-row quantisation to signed ints in [-qmax, qmax]. Returns (codes int8, scales f16)."""
    W = np.asarray(W, np.float32)
    q = qmax(bits)
    s = np.abs(W).max(axis=1) / q
    s = np.where(s == 0, 1.0, s).astype(SCALE_DTYPE)
    codes = np.clip(np.rint(W / s.astype(np.float32)[:, None]), -q, q).astype(np.int8)
    return codes, s


def quant_int_matrix(W: np.ndarray, bits: int):
    """Symmetric single-scale (matrix-wise) quantisation."""
    W = np.asarray(W, np.float32)
    q = qmax(bits)
    s = np.float16(max(float(np.abs(W).max()) / q, 1e-12))
    codes = np.clip(np.rint(W / np.float32(s)), -q, q).astype(np.int8)
    return codes, np.array([s], SCALE_DTYPE)


def quant_ternary_rows(W: np.ndarray, delta_frac: float = 0.7):
    """Ternary {-1,0,+1} with threshold delta = delta_frac * mean|w| (TWN-style) and an L2-optimal per-row scale."""
    W = np.asarray(W, np.float32)
    delta = delta_frac * np.abs(W).mean(axis=1, keepdims=True)
    codes = (np.sign(W) * (np.abs(W) > delta)).astype(np.int8)
    nz = np.maximum(np.abs(codes).sum(axis=1), 1)
    s = (np.abs(W) * np.abs(codes)).sum(axis=1) / nz
    return codes, np.where(s == 0, 1.0, s).astype(SCALE_DTYPE)


def quant_binary_rows(W: np.ndarray):
    """Binary {-1,+1} with L2-optimal per-row scale mean|w| (XNOR-Net style)."""
    W = np.asarray(W, np.float32)
    codes = np.where(W >= 0, 1, -1).astype(np.int8)
    s = np.abs(W).mean(axis=1)
    return codes, np.where(s == 0, 1.0, s).astype(SCALE_DTYPE)


def dequant_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    s = scales.astype(np.float32)
    return codes.astype(np.float32) * (s[:, None] if s.size == codes.shape[0] else s[0])


# --------------------------------------------------------------------------------------------- bit packing
def pack_signs(S: np.ndarray) -> bytes:
    """Pack a ±1 array row-major into bits (1 = +1, 0 = -1), MSB-first within each byte (numpy.packbits order)."""
    S = np.asarray(S)
    if not np.all(np.abs(S) == 1):
        raise ValueError("pack_signs expects entries in {-1,+1}")
    return np.packbits((S.ravel() > 0).astype(np.uint8)).tobytes()


def unpack_signs(buf: bytes, shape) -> np.ndarray:
    n = int(np.prod(shape))
    if len(buf) != (n + 7) // 8:
        raise ValueError("sign buffer length mismatch")
    bits = np.unpackbits(np.frombuffer(buf, np.uint8))[:n]
    return (bits.astype(np.int8) * 2 - 1).reshape(shape)


def pack_int(codes: np.ndarray, bits: int) -> bytes:
    """Pack signed ints of width `bits` (two's complement within the field), little-end-first fields in each byte
    for bits in {2,4}; bits=3 uses a continuous little-endian bit stream; bits=8 is raw int8."""
    c = np.asarray(codes, np.int16).ravel()
    if bits == 8:
        return c.astype(np.int8).tobytes()
    mask = (1 << bits) - 1
    u = (c & mask).astype(np.uint32)
    nbits = u.size * bits
    out = np.zeros((nbits + 7) // 8, np.uint8)
    pos = np.arange(u.size) * bits
    for b in range(bits):
        bitpos = pos + b
        np.bitwise_or.at(out, bitpos // 8, (((u >> b) & 1) << (bitpos % 8)).astype(np.uint8))
    return out.tobytes()


def unpack_int(buf: bytes, n: int, bits: int) -> np.ndarray:
    if bits == 8:
        if len(buf) != n:
            raise ValueError("int8 buffer length mismatch")
        return np.frombuffer(buf, np.int8).astype(np.int8).copy()
    if len(buf) != (n * bits + 7) // 8:
        raise ValueError("packed int buffer length mismatch")
    b = np.frombuffer(buf, np.uint8)
    pos = np.arange(n) * bits
    u = np.zeros(n, np.int16)
    for k in range(bits):
        bp = pos + k
        u |= (((b[bp // 8] >> (bp % 8)) & 1).astype(np.int16) << k)
    sign = 1 << (bits - 1)
    return np.where(u & sign, u - (1 << bits), u).astype(np.int8)


def packed_nbytes(n: int, bits: int) -> int:
    return n if bits == 8 else (n * bits + 7) // 8
