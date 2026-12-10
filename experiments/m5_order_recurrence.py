"""M5a: Grassmann inside the recurrence on the temporal-order task (criteria pre-registered in docs/BENCHMARK_PROTOCOL.md).

    python experiments/m5_order_recurrence.py [--seeds 5] [--procs 4] [--quick]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ARMS = ["gru", "lstm", "grass_gru", "sym_gru"]
EVAL_DELAYS = [10, 30, 60, 120, 240]
TRAIN = {"steps": 2000, "batch": 64, "lr": 3e-3, "cap_start": 10, "cap_end": 60, "ramp_steps": 1500, "min_delay": 5,
         "eval_n": 2048, "param_target_arm": "gru", "param_target_H": 32}


def job(args):
    arm, seed, quick, steps = args
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    from geometria.world_models import order_task as ot
    tr = dict(TRAIN)
    if quick:
        tr.update(steps=300, ramp_steps=200, eval_n=256)
    if steps:  # low-budget variant (M5a-2): same schedule shape, ramp over the first 75% of steps
        tr.update(steps=steps, ramp_steps=int(0.75 * steps))
    target = ot.n_params(ot.SeqModel("gru", tr["param_target_H"]))
    H = ot.matched_H(arm, target)
    torch.manual_seed(seed)
    m = ot.SeqModel(arm, H)
    opt = torch.optim.Adam(m.parameters(), tr["lr"])
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    losses = []
    for s in range(tr["steps"]):
        cap = tr["cap_start"] + (tr["cap_end"] - tr["cap_start"]) * min(1.0, s / tr["ramp_steps"])
        delay = int(torch.randint(tr["min_delay"], int(cap) + 1, (1,), generator=g))
        x, y = ot.batch(tr["batch"], delay, g)
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    train_s = time.time() - t0
    acc = {}
    with torch.no_grad():
        for d in EVAL_DELAYS:
            ge = torch.Generator().manual_seed(10 ** 6 + 1000 * seed + d)
            correct = []
            for i in range(0, tr["eval_n"], 512):
                x, y = ot.batch(min(512, tr["eval_n"] - i), d, ge)
                correct.append((m(x).argmax(-1) == y).float())
            acc[d] = float(torch.cat(correct).mean())
    return {"arm": arm, "seed": seed, "H": H, "params": ot.n_params(m), "acc": acc, "train_s": round(train_s, 1),
            "final_loss": float(np.mean(losses[-50:]))}


def tci(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return (float("nan"), float("nan"))
    from scipy import stats
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return (float(d.mean() - h), float(d.mean() + h))


def primary(r):
    return 100 * (r["acc"][60] + r["acc"][120]) / 2


def verdict(cis_means):
    (c1, m1), (c2, m2) = cis_means
    if (c1[1] < 0) or (c2[1] < 0):
        return "negative"
    if c1[0] > 0 and c2[0] > 0:
        return "breakthrough" if m1 >= 5 and m2 >= 5 else "positive-small"
    return "null"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=0, help="override training steps (M5a-2 uses 300)")
    a = ap.parse_args()
    tag = f"_steps{a.steps}" if a.steps else ""
    from geometria.evidence.records import Run
    jobs = [(arm, s, a.quick, a.steps) for s in range(a.seeds) for arm in ARMS]
    cfg = {"arms": ARMS, "train": TRAIN, "steps_override": a.steps, "eval_delays": EVAL_DELAYS, "seeds": a.seeds, "quick": a.quick}
    with Run("campaign-e", "m5a-order-recurrence" + tag.replace("_", "-") + ("-quick" if a.quick else ""), config=cfg, split="synthetic-order-task",
             status="screening" if a.quick else "completed",
             limitations=["synthetic task", "single task family", "CPU budget: 2,000 steps"]) as run:
        res = []
        with mp.get_context("spawn").Pool(a.procs) as pool:
            for r in pool.imap_unordered(job, jobs):
                res.append(r)
                print(f"{r['arm']:10s} s{r['seed']} H={r['H']} p={r['params']} " +
                      " ".join(f"d{d}={v:.3f}" for d, v in r["acc"].items()) + f" t={r['train_s']}s", flush=True)
        res.sort(key=lambda r: (r["arm"], r["seed"]))
        table = {}
        for arm in ARMS:
            rs = [r for r in res if r["arm"] == arm]
            table[arm] = {"H": rs[0]["H"], "params": rs[0]["params"],
                          "acc_mean": {d: float(np.mean([r["acc"][d] for r in rs]) * 100) for d in EVAL_DELAYS},
                          "primary_mean": float(np.mean([primary(r) for r in rs])),
                          "primary_per_seed": [round(primary(r), 2) for r in rs]}
        by = {(r["arm"], r["seed"]): r for r in res}
        comps, cm = [], []
        for ref in ["gru", "sym_gru", "lstm"]:
            d = [primary(by[("grass_gru", s)]) - primary(by[(ref, s)]) for s in range(a.seeds)]
            ci = tci(d)
            comps.append({"comparison": f"grass_gru - {ref}", "mean_pp": float(np.mean(d)), "ci95": ci,
                          "per_seed": [round(x, 2) for x in d]})
            if ref != "lstm":
                cm.append((ci, float(np.mean(d))))
        v = verdict(cm)
        if a.steps:  # M5a-2 hypotheses
            h = lambda c: "supported" if c["mean_pp"] >= 5 and c["ci95"][0] > 0 else "not supported"
            v = f"H1 (vs gru): {h(comps[0])}; H2 (vs sym_gru): {h(comps[1])}"
        run.results = {"table": table, "comparisons": comps, "verdict": v}
    name = "m5a_order_recurrence" + tag + ("_quick" if a.quick else "")
    json.dump({"config": cfg, "table": table, "comparisons": comps, "verdict": v, "runs": res},
              open(os.path.join(ROOT, "reports", name + ".json"), "w"), indent=1)
    L = ["| Arm | H | Params | " + " | ".join(f"d={d}" for d in EVAL_DELAYS) + " | Primary (60,120) | Per seed |",
         "|---|---:|---:|" + "---:|" * len(EVAL_DELAYS) + "---:|---|"]
    for k, t in table.items():
        L.append(f"| {k} | {t['H']} | {t['params']:,} | " + " | ".join(f"{t['acc_mean'][d]:.1f}" for d in EVAL_DELAYS) +
                 f" | {t['primary_mean']:.1f} | {t['primary_per_seed']} |")
    L += ["", "| Comparison | Mean Δ (pp) | Seed t-CI95 | Per seed |", "|---|---:|---|---|"]
    for c in comps:
        L.append(f"| {c['comparison']} | {c['mean_pp']:+.2f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['per_seed']} |")
    L += ["", f"Pre-registered verdict for grass_gru: **{v}** (chance = 8.3%)."]
    open(os.path.join(ROOT, "reports", name + ".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
