"""Milestone 2: does a causal Grassmann read-out over GRU hidden-state history help a parameter-matched GRU policy?

    python experiments/m2_grassmann_policy.py [--seeds 5] [--procs 4] [--quick]

Pre-registered criteria: docs/BENCHMARK_PROTOCOL.md ("Pre-registered Milestone 2 criteria").
Arms (all trained identically by BC + DAgger with MapperExpert labels on the `train` split):
  A  gru32                     plain GRU, H=32
  B  gru+grassmann_factorised  GRU-H' + factorised antisymmetric mixer (r=8, K=8, offsets 1,2,4,8), params matched to A
  C  gru+symmetric_control     same as B but symmetric features (ablation: is antisymmetry what matters?)
  D  gru+grassmann_full        GRU-H'' + full Plücker mixer (r=8, N=28), params matched to A
Evaluation: closed-loop success on `validation` (1,024 layouts), fp32 and INT8-row export; paired by layout.
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OFFS = (1, 2, 4, 8)
ARMS = {
    "A_gru": None,
    "A2_gru_bytes_matched": None,  # H=35: INT8 export within ~1% of arm B's bytes
    "B_grassmann_factorised": {"r": 8, "offsets": OFFS, "mode": "factorised", "k_features": 8},
    "C_symmetric_control": {"r": 8, "offsets": OFFS, "mode": "symmetric", "k_features": 8},
    "D_grassmann_full": {"r": 8, "offsets": OFFS, "mode": "full"},
}
BASE_H = 32
TRAIN = dict(rounds=6, episodes_per_round=768, epochs=12, lr=3e-3, batch=64, beta0=1.0, beta_decay=0.5, max_episodes=4000)


def job(args):
    arm, seed, quick, outdir = args
    import torch
    torch.set_num_threads(1)
    from geometria.policy.geo_policy import GeoGRUPolicy, n_params, matched_hidden, int8_fake_quant_, int8_export_bytes
    from geometria.training.dagger import dagger
    from geometria.baselines import rollout
    mx = ARMS[arm]
    target = n_params(GeoGRUPolicy(BASE_H))
    H = (35 if arm == "A2_gru_bytes_matched" else BASE_H) if mx is None else matched_hidden(target, mx)
    torch.manual_seed(seed)
    model = GeoGRUPolicy(H, mx)
    tr = dict(TRAIN)
    if quick:
        tr.update(rounds=2, episodes_per_round=128, epochs=2)
    t0 = time.time()
    hist = dagger(model, seed, **tr)
    train_s = time.time() - t0
    vs = rollout.seeds("validation", 128 if quick else None)
    succ = rollout.run(model, vs)["success"]
    exp = int8_export_bytes(model)
    os.makedirs(outdir, exist_ok=True)
    gpath = os.path.join(outdir, f"{arm}_s{seed}.int8.gmtr")
    open(gpath, "wb").write(exp["data"])
    torch.save(model.state_dict(), os.path.join(outdir, f"{arm}_s{seed}.pt"))
    int8_fake_quant_(model)
    succ8 = rollout.run(model, vs)["success"]
    return {"arm": arm, "seed": seed, "hidden": H, "params": n_params(model), "mixer": mx, "train": tr,
            "history": hist, "train_s": round(train_s, 1), "n": int(len(vs)),
            "success_fp32": succ.astype(int).tolist(), "success_int8": succ8.astype(int).tolist(),
            "int8_file_bytes": exp["file_bytes"], "int8_file": os.path.relpath(gpath, ROOT)}


def paired_summary(res, a, b, key):
    from geometria.evaluation.stats import mcnemar_counts
    from scipy import stats as st
    diffs, bb, cc = [], 0, 0
    for s in sorted({r["seed"] for r in res}):
        ra = next(r for r in res if r["arm"] == a and r["seed"] == s)
        rb = next(r for r in res if r["arm"] == b and r["seed"] == s)
        xa, xb = np.array(ra[key]), np.array(rb[key])
        diffs.append(100 * (xb.mean() - xa.mean()))
        bb += int((xa & (1 - xb)).sum()); cc += int(((1 - xa) & xb).sum())
    d = np.array(diffs)
    n = len(d)
    ci = (float(d.mean() - st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)),
          float(d.mean() + st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))) if n > 1 else (float("nan"),) * 2
    return {"comparison": f"{b} - {a}", "metric": key, "per_seed_pp": d.round(2).tolist(), "mean_pp": float(d.mean()),
            "seed_t_ci95_pp": ci, "pooled_discordant": {"a_only": bb, "b_only": cc}, "pooled_mcnemar_p": mcnemar_counts(bb, cc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from geometria.evidence.records import Run
    outdir = os.path.join(ROOT, "artifacts", "m2" + ("_quick" if a.quick else ""))
    jobs = [(arm, s, a.quick, outdir) for s in range(a.seeds) for arm in ARMS]
    cfg = {"arms": {k: v for k, v in ARMS.items()}, "base_hidden": BASE_H, "train": TRAIN, "seeds": a.seeds,
           "quick": a.quick, "eval_split": "validation"}
    with Run("campaign-b", "m2-grassmann-readout-policy" + ("-quick" if a.quick else ""), config=cfg, seed=None,
             split="validation", status="screening" if a.quick else "completed",
             limitations=["single task (PICO GridWorld)", "BC+DAgger with expert labels only, no KD or QAT",
                          "final-round model, no early stopping"]) as run:
        with mp.get_context("spawn").Pool(a.procs) as pool:
            res = []
            for r in pool.imap_unordered(job, jobs):
                res.append(r)
                print(f"{r['arm']:24s} seed={r['seed']} H={r['hidden']} params={r['params']} "
                      f"fp32={np.mean(r['success_fp32']):.3f} int8={np.mean(r['success_int8']):.3f} "
                      f"bytes={r['int8_file_bytes']} train={r['train_s']}s", flush=True)
        res.sort(key=lambda r: (r["arm"], r["seed"]))
        table = {}
        for arm in ARMS:
            rs = [r for r in res if r["arm"] == arm]
            f = np.array([np.mean(r["success_fp32"]) for r in rs]) * 100
            q = np.array([np.mean(r["success_int8"]) for r in rs]) * 100
            table[arm] = {"hidden": rs[0]["hidden"], "params": rs[0]["params"], "int8_file_bytes": rs[0]["int8_file_bytes"],
                          "fp32_mean": float(f.mean()), "fp32_sd": float(f.std(ddof=1)) if len(f) > 1 else 0.0,
                          "fp32_median": float(np.median(f)), "fp32_per_seed": f.round(2).tolist(),
                          "int8_mean": float(q.mean()), "int8_per_seed": q.round(2).tolist(),
                          "train_s_mean": float(np.mean([r["train_s"] for r in rs]))}
        comps = [paired_summary(res, "A_gru", b, k) for b in ("B_grassmann_factorised", "C_symmetric_control", "D_grassmann_full")
                 for k in ("success_fp32", "success_int8")]
        comps.append(paired_summary(res, "C_symmetric_control", "B_grassmann_factorised", "success_fp32"))
        comps.append(paired_summary(res, "A2_gru_bytes_matched", "B_grassmann_factorised", "success_int8"))
        prim = next(c for c in comps if c["comparison"] == "B_grassmann_factorised - A_gru" and c["metric"] == "success_fp32")
        verdict = ("supported" if prim["mean_pp"] >= 5 and prim["seed_t_ci95_pp"][0] > 0 else
                   "not supported (null or negative)")
        run.results = {"table": table, "comparisons": comps, "primary_verdict": verdict}
        run.artifacts = [os.path.join(ROOT, r["int8_file"]) for r in res]
    out = {"config": cfg, "table": table, "comparisons": comps, "primary_verdict": verdict, "runs": res}
    name = "m2_grassmann_policy" + ("_quick" if a.quick else "")
    json.dump(out, open(os.path.join(ROOT, "reports", name + ".json"), "w"), indent=1)
    L = [f"Primary criterion (B − A ≥ 5 pp with seed CI > 0): **{verdict}**", "",
         "| Arm | H | Params | INT8 file bytes | fp32 success mean ± sd (median) | INT8 success mean | per-seed fp32 |",
         "|---|---:|---:|---:|---|---:|---|"]
    for k, t in table.items():
        L.append(f"| {k} | {t['hidden']} | {t['params']:,} | {t['int8_file_bytes']:,} | {t['fp32_mean']:.1f} ± {t['fp32_sd']:.1f} ({t['fp32_median']:.1f}) | {t['int8_mean']:.1f} | {t['fp32_per_seed']} |")
    L += ["", "| Comparison | Metric | Mean Δ (pp) | Seed t-CI95 | Per seed | Pooled McNemar p |", "|---|---|---:|---|---|---:|"]
    for c in comps:
        L.append(f"| {c['comparison']} | {c['metric']} | {c['mean_pp']:+.2f} | [{c['seed_t_ci95_pp'][0]:+.2f}, {c['seed_t_ci95_pp'][1]:+.2f}] | {c['per_seed_pp']} | {c['pooled_mcnemar_p']:.3g} |")
    open(os.path.join(ROOT, "reports", name + ".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
