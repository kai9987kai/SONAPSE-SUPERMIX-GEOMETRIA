import subprocess

import pytest

from geometria.baselines import rollout
from geometria.runtime import js

from test_runtime_c99 import _model  # same model builder as the C parity test

pytestmark = pytest.mark.skipif(js.node() is None, reason="node not installed")


@pytest.mark.parametrize("kind", ["bf", "int4", "f32"])
def test_python_js_action_and_logit_parity(tmp_path, kind):
    r = js.parity(_model(tmp_path, kind), rollout.seeds("dev", 8))
    assert r["action_mismatches"] == 0
    assert r["max_abs_logit_diff"] < 1e-3


def test_js_rejects_corrupt(tmp_path):
    p = _model(tmp_path, "bf")
    data = bytearray(open(p, "rb").read())
    data[len(data) // 2] ^= 0x40
    bad = tmp_path / "bad.gmtr"
    bad.write_bytes(bytes(data))
    assert subprocess.run([js.node(), js.CLI, "info", str(bad)], capture_output=True).returncode == 1
    ok = subprocess.run([js.node(), js.CLI, "info", p], capture_output=True, text=True)
    assert ok.returncode == 0 and "binfactor" in ok.stdout
