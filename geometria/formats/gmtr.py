"""GMTR v1: a versioned, separately documented container for GEOMETRIA compressed tensors.

It does NOT replace or modify .pico v1/v2 (those stay readable through geometria.baselines). Layout, little-endian:
   0  4s  magic b"GMTR"
   4  u16 version (1)
   6  u16 flags (0)
   8  u32 header_len (<= MAX_HEADER)
  12  ... UTF-8 JSON header {"model": {...}, "tensors": [...], "meta": {...}}
  ... zero padding to 8-byte alignment, then payload
  end-32: SHA-256 of all preceding bytes
Tensor encodings (all scales FP16):
  f32 | f16                   raw
  int8|int4|int3|int2 _row    packed signed codes + per-row scale
  ternary_row                 2-bit codes {-1,0,1} + per-row scale
  binary_row                  1 bit/weight + per-row scale
  binfactor                   list of paths, each: U signs (dout*r bits), V signs (din*r bits), h, l, g
Every byte of the file is counted by `byte_report` (payload per tensor, header, padding, checksum).
Loading validates magic, version, header bounds, checksum, shapes, offsets, total element budget and encodings.
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

from ..compression.binary_factor import BinaryFactorisation, BinaryPath
from ..compression.quant import (dequant_rows, pack_int, pack_signs, packed_nbytes, unpack_int, unpack_signs)

MAGIC, VERSION = b"GMTR", 1
MAX_HEADER = 1 << 20
MAX_DIM = 1 << 20
MAX_ELEMS = 1 << 28  # safe allocation limit (elements per file)
INT_BITS = {"int8_row": 8, "int4_row": 4, "int3_row": 3, "int2_row": 2, "ternary_row": 2}


class GmtrFormatError(ValueError):
    pass


def _check_shape(shape):
    if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(d, int) and 0 < d <= MAX_DIM for d in shape)):
        raise GmtrFormatError(f"bad shape {shape}")


# ------------------------------------------------------------------------------------------------------- write
def encode_tensor(name, enc, obj):
    """Returns (entry, list of (section_name, bytes)). obj is an ndarray, (codes, scales) or BinaryFactorisation."""
    if enc in ("f32", "f16"):
        a = np.asarray(obj, np.float32)
        if a.ndim == 1:
            a = a[None]
        raw = a.astype("<f4" if enc == "f32" else "<f2").tobytes()
        return {"name": name, "encoding": enc, "shape": list(a.shape)}, [("data", raw)]
    if enc in INT_BITS or enc == "binary_row":
        codes, scales = obj
        shape = list(codes.shape)
        if enc == "binary_row":
            data = pack_signs(codes)
        else:
            data = pack_int(codes, INT_BITS[enc])
        return ({"name": name, "encoding": enc, "shape": shape},
                [("data", data), ("scale", np.asarray(scales).astype("<f2").tobytes())])
    if enc == "binfactor":
        fac: BinaryFactorisation = obj
        dout, din = fac.paths[0].U.shape[0], fac.paths[0].V.shape[0]
        secs, ranks = [], []
        for k, p in enumerate(fac.paths):
            ranks.append(int(p.rank))
            secs += [(f"p{k}.U", pack_signs(p.U)), (f"p{k}.V", pack_signs(p.V)), (f"p{k}.h", p.h.astype("<f2").tobytes()),
                     (f"p{k}.l", p.l.astype("<f2").tobytes()), (f"p{k}.g", p.g.astype("<f2").tobytes())]
        return {"name": name, "encoding": enc, "shape": [dout, din], "ranks": ranks}, secs
    raise GmtrFormatError(f"unsupported encoding {enc}")


def write(tensors: list, model: dict | None = None, meta: dict | None = None) -> bytes:
    """tensors: list of (name, encoding, obj)."""
    entries, payload = [], bytearray()
    for name, enc, obj in tensors:
        e, secs = encode_tensor(name, enc, obj)
        e["sections"] = {}
        for sname, b in secs:
            pad = (-len(payload)) % 2  # 2-byte alignment for f16 sections
            payload += b"\0" * pad
            e["sections"][sname] = {"offset": len(payload), "nbytes": len(b)}
            payload += b
        entries.append(e)
    hdr = json.dumps({"model": model or {}, "tensors": entries, "meta": meta or {}}, separators=(",", ":"),
                     sort_keys=True).encode()
    if len(hdr) > MAX_HEADER:
        raise GmtrFormatError("header too large")
    head = struct.pack("<4sHHI", MAGIC, VERSION, 0, len(hdr)) + hdr
    head += b"\0" * ((-len(head)) % 8)
    body = head + bytes(payload)
    return body + hashlib.sha256(body).digest()


# ------------------------------------------------------------------------------------------------------- read
def _expected(enc, shape, sname, ranks=None):
    n = shape[0] * shape[1]
    if enc == "f32":
        return 4 * n
    if enc == "f16":
        return 2 * n
    if sname == "scale":
        return 2 * shape[0]
    if enc in INT_BITS:
        return packed_nbytes(n, INT_BITS[enc])
    if enc == "binary_row":
        return (n + 7) // 8
    if enc == "binfactor":
        k, part = sname.split(".")
        r = ranks[int(k[1:])]
        return {"U": (shape[0] * r + 7) // 8, "V": (shape[1] * r + 7) // 8, "h": 2 * shape[0], "l": 2 * r,
                "g": 2 * shape[1]}[part]
    raise GmtrFormatError(f"unsupported encoding {enc}")


REQUIRED = {"f32": ["data"], "f16": ["data"], "binary_row": ["data", "scale"]}


def parse(data: bytes, verify: bool = True):
    """Returns (header, {name: ndarray | BinaryFactorisation})."""
    if len(data) < 12 + 32:
        raise GmtrFormatError("file too small")
    magic, ver, flags, hlen = struct.unpack_from("<4sHHI", data, 0)
    if magic != MAGIC:
        raise GmtrFormatError("bad magic")
    if ver != VERSION:
        raise GmtrFormatError(f"unsupported version {ver}")
    if flags != 0:
        raise GmtrFormatError("unsupported flags")
    if hlen > MAX_HEADER or 12 + hlen > len(data) - 32:
        raise GmtrFormatError("bad header length")
    if verify and hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise GmtrFormatError("checksum mismatch")
    try:
        hdr = json.loads(data[12:12 + hlen].decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise GmtrFormatError(f"bad header json: {e}") from e
    p0 = (12 + hlen + 7) // 8 * 8
    plen = len(data) - 32 - p0
    if plen < 0:
        raise GmtrFormatError("truncated payload")
    out, total = {}, 0
    for t in hdr.get("tensors", []):
        enc, shape = t.get("encoding"), t.get("shape")
        _check_shape(shape)
        total += shape[0] * shape[1]
        if total > MAX_ELEMS:
            raise GmtrFormatError("element budget exceeded")
        ranks = t.get("ranks")
        if enc == "binfactor":
            if not (isinstance(ranks, list) and 0 < len(ranks) <= 8 and all(isinstance(r, int) and 0 < r <= min(shape) for r in ranks)):
                raise GmtrFormatError("bad ranks")
            need = [f"p{k}.{x}" for k in range(len(ranks)) for x in "UVhlg"]
        elif enc in INT_BITS:
            need = ["data", "scale"]
        elif enc in REQUIRED:
            need = REQUIRED[enc]
        else:
            raise GmtrFormatError(f"unsupported encoding {enc!r} (tensor {t.get('name')})")
        secs = t.get("sections", {})
        raw = {}
        for s in need:
            if s not in secs:
                raise GmtrFormatError(f"missing section {s} in {t.get('name')}")
            o, nb = secs[s]["offset"], secs[s]["nbytes"]
            if not (isinstance(o, int) and isinstance(nb, int)) or o < 0 or o + nb > plen:
                raise GmtrFormatError(f"section out of bounds: {t.get('name')}.{s}")
            if nb != _expected(enc, shape, s, ranks):
                raise GmtrFormatError(f"bad section size: {t.get('name')}.{s}")
            raw[s] = data[p0 + o:p0 + o + nb]
        n = shape[0] * shape[1]
        if enc == "f32":
            v = np.frombuffer(raw["data"], "<f4").astype(np.float32).reshape(shape)
        elif enc == "f16":
            v = np.frombuffer(raw["data"], "<f2").astype(np.float32).reshape(shape)
        elif enc == "binary_row":
            v = dequant_rows(unpack_signs(raw["data"], shape), np.frombuffer(raw["scale"], "<f2"))
        elif enc in INT_BITS:
            v = dequant_rows(unpack_int(raw["data"], n, INT_BITS[enc]).reshape(shape), np.frombuffer(raw["scale"], "<f2"))
        else:
            paths = []
            for k, r in enumerate(ranks):
                f16 = lambda s: np.frombuffer(raw[f"p{k}.{s}"], "<f2").astype(np.float32)  # noqa: E731
                paths.append(BinaryPath(h=f16("h"), U=unpack_signs(raw[f"p{k}.U"], (shape[0], r)), l=f16("l"),
                                        V=unpack_signs(raw[f"p{k}.V"], (shape[1], r)), g=f16("g")))
            v = BinaryFactorisation(paths=paths, rotation="stored")
        out[t["name"]] = v
    return hdr, out


def load(path, verify=True):
    with open(path, "rb") as f:
        return parse(f.read(), verify)


def byte_report(data: bytes) -> dict:
    """Exact accounting of every byte in a GMTR file."""
    _, _, _, hlen = struct.unpack_from("<4sHHI", data, 0)
    hdr = json.loads(data[12:12 + hlen])
    p0 = (12 + hlen + 7) // 8 * 8
    per, used = {}, 0
    for t in hdr["tensors"]:
        nb = sum(s["nbytes"] for s in t["sections"].values())
        per[t["name"]] = {"encoding": t["encoding"], "shape": t["shape"], "payload_bytes": nb}
        used += nb
    payload = len(data) - 32 - p0
    return {"file_bytes": len(data), "fixed_header": 12, "json_header": hlen, "header_pad": p0 - 12 - hlen,
            "tensor_payload": used, "section_alignment_pad": payload - used, "checksum": 32, "tensors": per}
