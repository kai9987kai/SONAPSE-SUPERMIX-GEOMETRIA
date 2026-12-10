"""Build dashboard/index.html: one self-contained file (no network), embedding

* the JavaScript GMTR runtime (runtime_js/gmtr.js) and one real exported model (base64),
* real evaluation episodes recorded by the Python reference runtime (layouts + actions) for replay and an
  in-browser parity check,
* the reports and negative results as Markdown.

    python -m geometria.dashboard.build [--model artifacts/m3/Q2_bf64_teacherinit_s0.gmtr] [--n 24]
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template.html")
DEFAULT_MODEL = os.path.join(ROOT, "artifacts", "m3", "Q2_bf64_teacherinit_s0.gmtr")
DOCS = ["NEGATIVE_RESULTS.md", "LIMITATIONS.md", "docs/STATUS.md", "docs/BENCHMARK_PROTOCOL.md", "docs/DIRECTIVE_COVERAGE.md"]


def record_episodes(model_path, split="dev", n=24):
    from ..baselines import rollout
    from ..baselines.ascent_vendor.env import GridWorld
    from ..formats import gmtr
    from ..policy.gru_numpy import FactorGRUAgent
    _, L = gmtr.load(model_path)
    eps = []
    for s in rollout.seeds(split, n):
        env = GridWorld(int(s))
        ag = FactorGRUAgent(L)
        ag.reset(1)
        walls = env.walls.astype(int).tolist()
        start, res = list(env.pos), sorted([list(r) for r in env.res])
        acts = []
        while not env.done:
            a = int(ag.step(env.obs()[None])[0])
            acts.append(a)
            env.step(a)
        eps.append({"seed": int(s), "walls": walls, "start": start, "res": res, "actions": acts, "success": bool(env.success)})
    return eps


def build(model_path=DEFAULT_MODEL, n=24, out=None):
    out = out or os.path.join(ROOT, "dashboard", "index.html")
    mb = open(model_path, "rb").read()
    docs = {}
    for p in DOCS + sorted(os.path.relpath(f, ROOT) for f in glob.glob(os.path.join(ROOT, "reports", "*.md"))):
        fp = os.path.join(ROOT, p)
        if os.path.exists(fp):
            docs[p] = open(fp, encoding="utf-8").read()
    data = {
        "model": {"name": os.path.relpath(model_path, ROOT), "sha256": hashlib.sha256(mb).hexdigest(),
                  "b64": base64.b64encode(mb).decode()},
        "episodes": record_episodes(model_path, "dev", n),
        "docs": docs,
    }
    html = open(TEMPLATE, encoding="utf-8").read()
    js = open(os.path.join(ROOT, "runtime_js", "gmtr.js"), encoding="utf-8").read()
    html = html.replace("/*__GMTR_JS__*/", js).replace("\"__DATA__\"", json.dumps(data).replace("</", "<\\/"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(html)
    return out, len(html)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geometria.dashboard.build")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    path, size = build(a.model, a.n, a.out)
    print(f"wrote {os.path.relpath(path, ROOT)} ({size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
