"""Build the C99 GMTR runtime and check Python/C parity (actions and logits) on closed-loop traces.

    python -m geometria.runtime.c99 parity MODEL.gmtr [--n 32] [--split dev]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "runtime_c99")
BUILD = os.path.join(ROOT, "build")


def compiler():
    for c in ("cc", "gcc", "clang"):
        if shutil.which(c):
            return c
    return None


def build(out=None) -> str:
    cc = compiler()
    if cc is None:
        raise RuntimeError("no C compiler found (install gcc/clang, or `pip install ziglang` and use `python -m ziglang cc`)")
    os.makedirs(BUILD, exist_ok=True)
    out = out or os.path.join(BUILD, "gmtr_cli" + (".exe" if os.name == "nt" else ""))
    cmd = [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-o", out,
           os.path.join(SRC, "gmtr_cli.c"), os.path.join(SRC, "gmtr_rt.c"), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return out


def record_traces(model_path, seeds):
    """Run the Python NumPy runtime closed-loop; return per-episode observations, actions and logits."""
    from ..baselines.ascent_vendor.env import GridWorld
    from ..formats import gmtr
    from ..policy.gru_numpy import FactorGRUAgent
    _, L = gmtr.load(model_path)
    eps = []
    for s in seeds:
        ag = FactorGRUAgent(L)
        ag.reset(1)
        env = GridWorld(int(s))
        O, A, G = [], [], []
        while not env.done:
            o = env.obs()
            a = int(ag.step(o[None])[0])
            O.append(o); A.append(a); G.append(ag.logits[0].copy())
            env.step(a)
        eps.append((np.array(O, np.float32), np.array(A), np.array(G)))
    return eps


def write_obs(eps, path):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(eps)))
        for O, _, _ in eps:
            f.write(struct.pack("<I", len(O)))
            f.write(O.astype("<f4").tobytes())


def parity(model_path, seeds, cli=None) -> dict:
    cli = cli or build()
    eps = record_traces(model_path, seeds)
    with tempfile.TemporaryDirectory() as d:
        ob = os.path.join(d, "obs.bin")
        write_obs(eps, ob)
        cmd = list(cli) if isinstance(cli, (list, tuple)) else [cli]
        r = subprocess.run(cmd + ["replay", model_path, ob], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"runtime failed ({r.returncode}): {r.stderr}")
    rows = [l.split() for l in r.stdout.strip().splitlines()]
    steps = sum(len(e[0]) for e in eps)
    if len(rows) != steps:
        raise RuntimeError(f"C produced {len(rows)} steps, Python {steps}")
    k, act_mis, max_dl, ep_mis = 0, 0, 0.0, 0
    for i, (_, A, G) in enumerate(eps):
        bad = False
        for t in range(len(A)):
            row = rows[k]; k += 1
            ca, cl = int(row[2]), np.array([float(x) for x in row[3:7]])
            max_dl = max(max_dl, float(np.abs(cl - G[t]).max()))
            if ca != A[t]:
                act_mis += 1; bad = True
        ep_mis += bad
    return {"model": os.path.relpath(model_path, ROOT), "episodes": len(eps), "steps": steps, "action_mismatches": act_mis,
            "episodes_with_mismatch": ep_mis, "max_abs_logit_diff": max_dl}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geometria.runtime.c99")
    ap.add_argument("action", choices=["build", "parity"])
    ap.add_argument("models", nargs="*")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args(argv)
    cli = build()
    if a.action == "build":
        print(cli)
        return 0
    from ..baselines import rollout
    res = [parity(m, rollout.seeds(a.split, a.n), cli) for m in a.models]
    print(json.dumps(res, indent=1))
    return 0 if all(r["action_mismatches"] == 0 for r in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
