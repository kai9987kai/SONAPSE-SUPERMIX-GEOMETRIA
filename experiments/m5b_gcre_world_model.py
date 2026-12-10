"""M5b: GCRE-style residual next-observation prediction (criteria pre-registered in docs/BENCHMARK_PROTOCOL.md).

    python experiments/m5b_gcre_world_model.py [--seeds 3] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ARMS = [("persistence", False), ("mean_shift", False), ("direct", False), ("residual", False), ("gcre", False),
        ("gcre_thr", False), ("direct", True), ("residual", True), ("gcre", True)]


def name(k, m):
    return k + ("_mem" if m else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from geometria.baselines.rollout import seeds
    from geometria.evidence.records import Run
    from geometria.regulation import gcre as G
    n_tr, n_te, ep = (150, 60, 5) if a.quick else (600, 256, 30)
    cfg = {"train_episodes": n_tr, "dev_episodes": n_te, "epochs": ep, "eps": 0.3, "arms": [name(*x) for x in ARMS],
           "seeds": a.seeds, "hidden": 128}
    with Run("campaign-e", "m5b-gcre-world-model" + ("-quick" if a.quick else ""), config=cfg, split="dev",
             status="screening", limitations=["single environment", "one-step prediction", "3 seeds"]) as run:
        tr = G.collect(seeds("train", n_tr), rng_seed=0)
        te = G.collect(seeds("dev", n_te), rng_seed=1)
        res = {}
        for k, m in ARMS:
            per = []
            for s in range(a.seeds if k not in ("persistence", "mean_shift") else 1):
                p = G.train_and_predict(k, tr, te, seed=s, epochs=ep, use_mem=m)
                per.append(G.metrics(p, te))
            res[name(k, m)] = per
            print(name(k, m), [round(x["change_f1"], 3) for x in per], flush=True)
        f1 = {k: [x["change_f1"] * 100 for x in v] for k, v in res.items()}
        d = {}
        for arm in ["residual", "gcre"]:
            d[arm + " - direct"] = [x - y for x, y in zip(f1[arm], f1["direct"])]
        for arm in ["direct", "residual", "gcre"]:
            d[arm + "_mem - " + arm] = [x - y for x, y in zip(f1[arm + "_mem"], f1[arm])]
        gc = ["residual - direct", "gcre - direct"]  # NOT direct_mem - direct (bug fixed 2026-12-10)
        helps = any(np.mean(d[k]) >= 3 and min(d[k]) > 0 for k in gc)
        hurts = all(max(d[k]) < 0 for k in gc)
        v1 = "GCRE framing helps" if helps else "GCRE framing hurts" if hurts else "inconclusive"
        v2 = "memory helps" if any(np.mean(v) >= 3 and min(v) > 0 for k, v in d.items() if "_mem" in k) else "memory: no pre-registered effect"
        run.results = {"change_f1": f1, "diffs_pp": d, "verdict": [v1, v2], "n_train": len(tr["x"]), "n_dev": len(te["x"])}
    out = "m5b_gcre_world_model" + ("_quick" if a.quick else "")
    json.dump({"config": cfg, "results": res, "diffs_pp": d, "verdict": [v1, v2], "n_train_transitions": len(tr["x"]),
               "n_dev_transitions": len(te["x"])}, open(os.path.join(ROOT, "reports", out + ".json"), "w"), indent=1)
    L = [f"Transitions: {len(tr['x']):,} train / {len(te['x']):,} dev.", "",
         "| Arm | Change F1 (mean, per seed) | Precision | Recall | Bit acc | Exact frame |", "|---|---|---:|---:|---:|---:|"]
    for k, v in res.items():
        mean = lambda key: np.mean([x[key] for x in v]) * 100
        L.append(f"| {k} | {mean('change_f1'):.1f} {[round(x['change_f1'] * 100, 1) for x in v]} | {mean('change_precision'):.1f} | "
                 f"{mean('change_recall'):.1f} | {mean('bit_acc'):.2f} | {mean('frame_exact'):.1f} |")
    L += ["", "| Difference (change-F1 pp) | Mean | Per seed |", "|---|---:|---|"]
    for k, v in d.items():
        L.append(f"| {k} | {np.mean(v):+.2f} | {[round(x, 2) for x in v]} |")
    L += ["", f"Pre-registered verdicts: **{v1}**; **{v2}**."]
    open(os.path.join(ROOT, "reports", out + ".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
