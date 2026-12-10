"""JavaScript GMTR runtime (runtime_js/gmtr.js) parity against the Python reference, via Node.

    python -m geometria.runtime.js parity MODEL.gmtr [--n 32] [--split dev]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from .c99 import ROOT, parity as _parity

CLI = os.path.join(ROOT, "runtime_js", "gmtr_cli.js")


def node():
    return shutil.which("node")


def parity(model_path, seeds) -> dict:
    if node() is None:
        raise RuntimeError("node not found")
    r = _parity(model_path, seeds, [node(), CLI])
    r["runtime"] = "js"
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geometria.runtime.js")
    ap.add_argument("action", choices=["parity"])
    ap.add_argument("models", nargs="+")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args(argv)
    from ..baselines import rollout
    res = [parity(m, rollout.seeds(a.split, a.n)) for m in a.models]
    print(json.dumps(res, indent=1))
    return 0 if all(r["action_mismatches"] == 0 for r in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
