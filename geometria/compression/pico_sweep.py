"""Campaign C screening: post-training compression of a .pico GRU policy, measured by exported bytes and task success.

For every method the two recurrent matrices (w_ih, w_hh) are compressed; the head is stored INT8 row-wise and biases
FP16 in every variant, so the comparison isolates the large matrices. Each variant is written to a real GMTR file,
re-loaded from bytes, and evaluated closed-loop. Reported bytes are the file size (everything counted).

No retraining (no QAT, no distillation recovery) happens here: this measures how much each representation loses
from post-training conversion alone. Results on the `dev` split are screening evidence, not held-out test results.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from ..baselines import rollout
from ..baselines.ascent_vendor import pico
from ..baselines.ascent_vendor.policy import GRUAgent
from ..baselines.ascent_vendor.stats import wilson
from ..evaluation.stats import mcnemar_counts
from ..formats import gmtr
from ..policy.gru_numpy import FactorGRUAgent
from . import quant, spectral
from .binary_factor import binary_factorise

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_METHODS = (
    ["int8_row", "int4_row", "int3_row", "int2_row", "ternary_row", "binary_row"]
    + [f"bf{r}_{rot}" for r in (16, 32, 64, 128) for rot in ("none", "random", "itq")]
    + [f"bf{r}_itq_ref" for r in (16, 32, 64)]
    + ["bf32+32_itq_ref", "bf64+64_itq_ref"]
)


def parse_method(m):
    if not m.startswith("bf"):
        return {"kind": m}
    body = m[2:]
    refine = body.endswith("_ref")
    body = body[:-4] if refine else body
    ranks, rot = body.split("_")
    r = [int(x) for x in ranks.split("+")]
    return {"kind": "binfactor", "rank": r[0], "residual_rank": r[1] if len(r) > 1 else 0, "rotation": rot,
            "refine_iters": 5 if refine else 0}


def encode_matrix(W, spec, seed=0):
    k = spec["kind"]
    if k in ("int8_row", "int4_row", "int3_row", "int2_row"):
        return k, quant.quant_int_rows(W, int(k[3]))
    if k == "ternary_row":
        return k, quant.quant_ternary_rows(W)
    if k == "binary_row":
        return k, quant.quant_binary_rows(W)
    if k == "binfactor":
        r = min(spec["rank"], min(W.shape))
        rr = min(spec["residual_rank"], min(W.shape)) if spec["residual_rank"] else 0
        return "binfactor", binary_factorise(W, r, rotation=spec["rotation"], refine_iters=spec["refine_iters"],
                                             residual_rank=rr, seed=seed)
    if k == "f16":
        return "f16", W
    raise ValueError(k)


def build_variant(T, method, seed=0):
    spec = parse_method(method)
    tensors = []
    for name in ("w_ih", "w_hh"):
        enc, obj = encode_matrix(T[name], spec, seed)
        tensors.append((name, enc, obj))
    tensors.append(("head_w", "int8_row", quant.quant_int_rows(T["head_w"], 8)))
    for b in ("b_ih", "b_hh", "head_b"):
        tensors.append((b, "f16", T[b]))
    return gmtr.write(tensors, model={"kind": "gru", "hidden": int(T["w_hh"].shape[1]), "in_dim": int(T["w_ih"].shape[1])},
                      meta={"method": method, "source": "pico1_teacher.pico"})


def evaluate(agent, seeds):
    r = rollout.run(agent, seeds)
    return r["success"]


def main(model_path, methods=None, split="dev", n=512, record=False, outdir=None, seed=0):
    methods = list(methods or DEFAULT_METHODS)
    if not record:
        return _sweep(model_path, methods, split, n, outdir, seed)
    from ..evidence.records import Run
    with Run("campaign-c", "pico1-ptq-compression-sweep", config={"methods": methods, "split": split, "n": n,
             "model_sha256": pico.sha256_file(model_path), "seed": seed}, seed=seed, split=split,
             status="screening", limitations=["post-training only, no QAT or distillation recovery",
                                              "dev split screening; not a held-out test",
                                              "single factorisation seed"]) as run:
        out = _sweep(model_path, methods, split, n, outdir, seed)
        run.results = out["summary"]
        run.artifacts = [os.path.join(ROOT, r["file"]) for r in out["summary"]["rows"] if "file" in r]
    return out


def _sweep(model_path, methods, split, n, outdir, seed):
    if split not in rollout.SELECTION_ALLOWED:
        raise ValueError("compression screening may only use selection-allowed splits")
    methods = methods or DEFAULT_METHODS
    outdir = outdir or os.path.join(ROOT, "artifacts", "campaign_c")
    os.makedirs(outdir, exist_ok=True)
    hdr, T = pico.load(model_path)
    T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    sd = rollout.seeds(split, n)
    base_bytes = os.path.getsize(model_path)
    base_succ = evaluate(GRUAgent(T, "source"), sd)
    rows = [{"method": "source .pico (INT4 QAT, as released)", "bytes": base_bytes, "wins": int(base_succ.sum()), "n": len(sd),
             "success": float(base_succ.mean()), "wilson95": wilson(int(base_succ.sum()), len(sd))}]
    mats = {k: spectral.describe(T[k]) for k in ("w_ih", "w_hh")}
    for m in methods:
        t0 = time.time()
        data = build_variant(T, m, seed)
        path = os.path.join(outdir, f"{os.path.splitext(os.path.basename(model_path))[0]}.{m}.gmtr")
        with open(path, "wb") as f:
            f.write(data)
        _, L = gmtr.parse(open(path, "rb").read())
        succ = evaluate(FactorGRUAgent(L, m), sd)
        rec = {}
        for k in ("w_ih", "w_hh"):
            Wh = L[k].dense() if hasattr(L[k], "dense") else L[k]
            rec[k] = {"rel_err": spectral.rel_error(T[k], Wh), "energy_retention": spectral.energy_retention(T[k], Wh)}
        nw = T["w_ih"].size + T["w_hh"].size
        br = gmtr.byte_report(data)
        mat_bytes = br["tensors"]["w_ih"]["payload_bytes"] + br["tensors"]["w_hh"]["payload_bytes"]
        b, c = int((base_succ & ~succ).sum()), int((~base_succ & succ).sum())
        rows.append({"method": m, "bytes": len(data), "matrix_payload_bytes": mat_bytes,
                     "effective_bpw_matrices": 8 * mat_bytes / nw, "wins": int(succ.sum()), "n": len(sd),
                     "success": float(succ.mean()), "wilson95": wilson(int(succ.sum()), len(sd)),
                     "paired_vs_source": {"source_only": b, "variant_only": c, "mcnemar_p": mcnemar_counts(b, c)},
                     "reconstruction": rec, "build_eval_s": round(time.time() - t0, 2), "file": os.path.relpath(path, ROOT)})
        print(f"{m:22s} {len(data):8d} B  bpw={rows[-1]['effective_bpw_matrices']:.3f}  "
              f"success={succ.mean():.3f}  relerr_hh={rec['w_hh']['rel_err']:.3f}", flush=True)
    summary = {"model": os.path.basename(model_path), "split": split, "n": len(sd), "seed": seed,
               "matrices": mats, "rows": rows}
    return {"summary": summary}
