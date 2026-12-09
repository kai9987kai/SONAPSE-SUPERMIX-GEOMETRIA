import json
import os
import struct

import numpy as np
import pytest

from geometria.baselines import provenance, rollout
from geometria.baselines.ascent_vendor import pico
from geometria.baselines.ascent_vendor.policy import GRUAgent
from geometria.compression import quant
from geometria.compression.binary_factor import binary_factorise
from geometria.evidence import records
from geometria.formats import gmtr
from geometria.policy.gru_numpy import FactorGRUAgent


def _sample():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((24, 16)).astype(np.float32)
    return W, [("a", "f32", W), ("b", "f16", W[0]), ("c", "int4_row", quant.quant_int_rows(W, 4)),
               ("d", "int3_row", quant.quant_int_rows(W, 3)), ("e", "ternary_row", quant.quant_ternary_rows(W)),
               ("f", "binary_row", quant.quant_binary_rows(W)),
               ("g", "binfactor", binary_factorise(W, 6, rotation="itq", residual_rank=4))]


def test_gmtr_roundtrip_and_byte_report():
    W, ts = _sample()
    data = gmtr.write(ts, model={"k": 1})
    hdr, out = gmtr.parse(data)
    np.testing.assert_array_equal(out["a"], W)
    np.testing.assert_allclose(out["c"], quant.dequant_rows(*quant.quant_int_rows(W, 4)))
    np.testing.assert_allclose(out["g"].dense(), ts[-1][2].dense(), atol=1e-6)
    br = gmtr.byte_report(data)
    total = br["fixed_header"] + br["json_header"] + br["header_pad"] + br["tensor_payload"] + br["section_alignment_pad"] + br["checksum"]
    assert total == len(data) == br["file_bytes"]
    assert br["tensors"]["g"]["payload_bytes"] == sum(len(p.to_bytes()) for p in ts[-1][2].paths)


def test_gmtr_rejects_corruption():
    _, ts = _sample()
    data = bytearray(gmtr.write(ts))
    bad = bytes(data[:-40]) + bytes([data[-40] ^ 1]) + bytes(data[-39:])
    with pytest.raises(gmtr.GmtrFormatError, match="checksum"):
        gmtr.parse(bad)
    with pytest.raises(gmtr.GmtrFormatError):
        gmtr.parse(b"XXXX" + bytes(data[4:]))
    with pytest.raises(gmtr.GmtrFormatError):
        gmtr.parse(bytes(data[:30]))
    # header lies about a section size (checksum recomputed so only the bounds logic can catch it)
    hlen = struct.unpack_from("<I", data, 8)[0]
    hdr = json.loads(data[12:12 + hlen])
    hdr["tensors"][0]["sections"]["data"]["nbytes"] += 4
    import hashlib
    newh = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode()
    head = struct.pack("<4sHHI", b"GMTR", 1, 0, len(newh)) + newh
    head += b"\0" * ((-len(head)) % 8)
    body = head + bytes(data[(12 + hlen + 7) // 8 * 8:-32])
    with pytest.raises(gmtr.GmtrFormatError):
        gmtr.parse(body + hashlib.sha256(body).digest())
    # unsupported encoding
    hdr = json.loads(data[12:12 + hlen])
    hdr["tensors"][0]["encoding"] = "int5_row"
    newh = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode()
    head = struct.pack("<4sHHI", b"GMTR", 1, 0, len(newh)) + newh
    head += b"\0" * ((-len(head)) % 8)
    body = head + bytes(data[(12 + hlen + 7) // 8 * 8:-32])
    with pytest.raises(gmtr.GmtrFormatError, match="unsupported encoding"):
        gmtr.parse(body + hashlib.sha256(body).digest())


def test_vendor_hashes_unchanged():
    assert all(v["ok"] for v in provenance.verify_vendor().values())


def test_teacher_artifact_and_param_count():
    p = provenance.artifact("pico1_teacher.pico", offline=True)
    assert os.path.getsize(p) == 129896
    _, T = pico.load(p)
    assert pico.param_count(T) == 241412


def test_teacher_quick_counts_are_deterministic_and_reset_is_clean():
    _, T = pico.load(provenance.artifact("pico1_teacher.pico", offline=True))
    s = rollout.seeds("hist_test0_200", 24)
    a = GRUAgent(T)
    r1 = rollout.run(a, s, record_actions=True)
    r2 = rollout.run(a, s, record_actions=True)  # same agent object: reset must clear state
    assert r1["actions"] == r2["actions"]


def test_factor_agent_matches_reference_on_dense_weights():
    _, T = pico.load(provenance.artifact("pico1_teacher.pico", offline=True))
    T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    s = rollout.seeds("dev", 16)
    a = rollout.run(GRUAgent(T), s, record_actions=True)["actions"]
    b = rollout.run(FactorGRUAgent(T), s, record_actions=True)["actions"]
    assert a == b  # action-trace parity


def test_locked_split_disjoint_from_selection_splits():
    lo, hi = rollout.SPLITS["geometria_locked"]
    for k, (a, b) in rollout.SPLITS.items():
        if k != "geometria_locked":
            assert b <= lo or a >= hi, k


def test_evidence_append_only(tmp_path):
    with records.Run("t", "unit", config={"x": 1}, runs_dir=str(tmp_path)) as run:
        run.results["v"] = 1
    with pytest.raises(RuntimeError):
        with records.Run("t", "unit-fail", config={"x": 2}, runs_dir=str(tmp_path)):
            raise RuntimeError("boom")
    recs = records.read("t", str(tmp_path))
    assert [r["status"] for r in recs] == ["completed", "failed"]
    assert "boom" in recs[1]["failure"]
    assert recs[0]["config_hash"] == records.canonical_hash({"x": 1})
    with pytest.raises(ValueError):
        records.append(recs[0], "t", str(tmp_path))
