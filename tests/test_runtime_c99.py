import os
import subprocess

import numpy as np
import pytest

from geometria.runtime import c99
from geometria.baselines import provenance, rollout
from geometria.baselines.ascent_vendor import pico
from geometria.compression import quant
from geometria.compression.binary_factor import binary_factorise
from geometria.formats import gmtr

pytestmark = pytest.mark.skipif(c99.compiler() is None, reason="no C compiler")


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    return c99.build(str(tmp_path_factory.mktemp("b") / "gmtr_cli"))


def _model(tmp_path, kind):
    _, T = pico.load(provenance.artifact("pico1_teacher.pico", offline=True))
    T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    enc = {"bf": lambda W: ("binfactor", binary_factorise(W, 16, rotation="itq", residual_rank=8)),
           "int4": lambda W: ("int4_row", quant.quant_int_rows(W, 4)),
           "f32": lambda W: ("f32", W)}[kind]
    ts = [(n,) + enc(T[n]) for n in ("w_ih", "w_hh")]
    ts += [("head_w", "int8_row", quant.quant_int_rows(T["head_w"], 8))] + [(b, "f16", T[b]) for b in ("b_ih", "b_hh", "head_b")]
    p = tmp_path / f"m_{kind}.gmtr"
    p.write_bytes(gmtr.write(ts))
    return str(p)


@pytest.mark.parametrize("kind", ["bf", "int4", "f32"])
def test_python_c_action_and_logit_parity(cli, tmp_path, kind):
    r = c99.parity(_model(tmp_path, kind), rollout.seeds("dev", 12), cli)
    assert r["action_mismatches"] == 0
    assert r["max_abs_logit_diff"] < 1e-3


def test_c_rejects_corrupt_and_truncated(cli, tmp_path):
    p = _model(tmp_path, "bf")
    data = bytearray(open(p, "rb").read())
    data[len(data) // 2] ^= 0x40
    bad = tmp_path / "bad.gmtr"
    bad.write_bytes(bytes(data))
    assert subprocess.run([cli, "info", str(bad)], capture_output=True).returncode == 1
    bad.write_bytes(bytes(data[:100]))
    assert subprocess.run([cli, "info", str(bad)], capture_output=True).returncode == 1
    ok = subprocess.run([cli, "info", p], capture_output=True, text=True)
    assert ok.returncode == 0 and "binfactor" in ok.stdout
