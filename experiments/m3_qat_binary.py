"""Milestone 3: QAT + KD of binary low-rank factor GRUs vs byte-matched INT4 GRUs. See docs/BENCHMARK_PROTOCOL.md.

    python experiments/m3_qat_binary.py [--seeds 3] [--procs 4] [--quick]
"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
ARMS = {  # name: (hidden, spec_ih, spec_hh, init_from_teacher)
    "Q1_bf32_teacherinit": (256, "bf32", "bf32", True),
    "D1_int4_h72": (72, "int4", "int4", False),
    "Q2_bf64_teacherinit": (256, "bf64", "bf64", True),
    "D2_int4_h88": (88, "int4", "int4", False),
    "Q3_bf32_randominit": (256, "bf32", "bf32", False),
}
TRAIN = dict(rounds=4, episodes_per_round=768, epochs=8, lr=2e-3, batch=64, beta0=1.0, beta_decay=0.5,
             max_episodes=3072, w_kd=0.5, kd_T=2.0)


def verdict(mean, ci):
    if mean >= 5 and ci[0] > 0:
        return "better"
    if ci[0] >= -5 and ci[1] <= 5:
        return "comparable"
    if mean <= -5 and ci[1] < 0:
        return "worse"
    return "inconclusive"


def job(args):
    arm, seed, quick, outdir = args
    import torch
    torch.set_num_threads(1)
    from geometria.training.qat import FactorGRU
    from geometria.training.dagger import dagger
    from geometria.baselines import provenance, rollout
    from geometria.baselines.ascent_vendor import pico
    from geometria.formats import gmtr
    from geometria.policy.gru_numpy import FactorGRUAgent
    H, si, sh, init = ARMS[arm]
    _, T = pico.load(provenance.artifact("pico1_teacher.pico", offline=True))
    T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    torch.manual_seed(seed)
    m = FactorGRU(H, si, sh)
    if init:
        m.init_from_tensors(T, "itq", seed)
    vs = rollout.seeds("validation", 128 if quick else None)
    succ0 = None
    if init:
        _, L0 = gmtr.parse(m.export())
        succ0 = float(rollout.run(FactorGRUAgent(L0), vs)["success"].mean())
    tr = dict(TRAIN)
    if quick:
        tr.update(rounds=1, episodes_per_round=64, epochs=1)
    t0 = time.time()
    hist = dagger(m, seed, teacher_T=T, seed_offset=200_000, **tr)
    train_s = time.time() - t0
    data = m.export(meta={"arm": arm, "seed": seed})
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{arm}_s{seed}.gmtr")
    open(path, "wb").write(data)
    _, L = gmtr.parse(open(path, "rb").read())
    succ = rollout.run(FactorGRUAgent(L), vs)["success"]
    return {"arm": arm, "seed": seed, "hidden": H, "specs": [si, sh], "teacher_init": init, "file_bytes": len(data),
            "byte_report": gmtr.byte_report(data), "shadow_fp32_training_bytes": m.shadow_param_bytes(),
            "success_before_training": succ0, "success": succ.astype(int).tolist(), "n": int(len(vs)),
            "history": hist, "train_s": round(train_s, 1), "file": os.path.relpath(path, ROOT)}


def paired(res, a, b):
    from scipy import stats as st
    from geometria.evaluation.stats import mcnemar_counts
    d, ao, bo = [], 0, 0
    for s in sorted({r["seed"] for r in res}):
        xa = np.array(next(r for r in res if r["arm"] == a and r["seed"] == s)["success"])
        xb = np.array(next(r for r in res if r["arm"] == b and r["seed"] == s)["success"])
        d.append(100 * (xb.mean() - xa.mean())); ao += int((xa & (1 - xb)).sum()); bo += int(((1 - xa) & xb).sum())
    d = np.array(d); n = len(d)
    hw = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    ci = (float(d.mean() - hw), float(d.mean() + hw))
    return {"comparison": f"{b} - {a}", "per_seed_pp": d.round(2).tolist(), "mean_pp": float(d.mean()), "seed_t_ci95_pp": ci,
            "pooled_mcnemar_p": mcnemar_counts(ao, bo), "verdict": verdict(float(d.mean()), ci)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from geometria.evidence.records import Run
    outdir = os.path.join(ROOT, "artifacts", "m3" + ("_quick" if a.quick else ""))
    jobs = [(arm, s, a.quick, outdir) for s in range(a.seeds) for arm in ARMS]
    cfg = {"arms": ARMS, "train": TRAIN, "seeds": a.seeds, "quick": a.quick, "eval": "validation, exported GMTR via NumPy runtime"}
    with Run("campaign-c", "m3-qat-binary-factors" + ("-quick" if a.quick else ""), config=cfg, split="validation",
             status="screening", limitations=["3 training seeds (screening)", "single task", "final-round model"]) as run:
        res = []
        with mp.get_context("spawn").Pool(a.procs) as pool:
            for r in pool.imap_unordered(job, jobs):
                res.append(r)
                print(f"{r['arm']:22s} s{r['seed']} bytes={r['file_bytes']} before={r['success_before_training']} "
                      f"after={np.mean(r['success']):.3f} train={r['train_s']}s", flush=True)
        res.sort(key=lambda r: (r["arm"], r["seed"]))
        table = {}
        for arm in ARMS:
            rs = [r for r in res if r["arm"] == arm]
            f = np.array([np.mean(r["success"]) for r in rs]) * 100
            table[arm] = {"file_bytes": rs[0]["file_bytes"], "shadow_fp32_training_bytes": rs[0]["shadow_fp32_training_bytes"],
                          "mean": float(f.mean()), "sd": float(f.std(ddof=1)) if len(f) > 1 else 0.0, "per_seed": f.round(2).tolist(),
                          "before_training": [r["success_before_training"] for r in rs]}
        comps = [paired(res, "D1_int4_h72", "Q1_bf32_teacherinit"), paired(res, "D2_int4_h88", "Q2_bf64_teacherinit"),
                 paired(res, "Q3_bf32_randominit", "Q1_bf32_teacherinit")]
        run.results = {"table": table, "comparisons": comps}
        run.artifacts = [os.path.join(ROOT, r["file"]) for r in res]
    name = "m3_qat_binary" + ("_quick" if a.quick else "")
    json.dump({"config": cfg, "table": table, "comparisons": comps, "runs": res}, open(os.path.join(ROOT, "reports", name + ".json"), "w"), indent=1)
    L = ["| Arm | File bytes | FP32 training state (not deployed) | Validation success mean ± sd | Per seed | Before training |", "|---|---:|---:|---|---|---|"]
    for k, t in table.items():
        L.append(f"| {k} | {t['file_bytes']:,} | {t['shadow_fp32_training_bytes']:,} | {t['mean']:.1f} ± {t['sd']:.1f} | {t['per_seed']} | {t['before_training']} |")
    L += ["", "| Comparison | Mean Δ (pp) | Seed t-CI95 | Per seed | Pooled McNemar p | Pre-registered verdict |", "|---|---:|---|---|---:|---|"]
    for c in comps:
        L.append(f"| {c['comparison']} | {c['mean_pp']:+.2f} | [{c['seed_t_ci95_pp'][0]:+.2f}, {c['seed_t_ci95_pp'][1]:+.2f}] | {c['per_seed_pp']} | {c['pooled_mcnemar_p']:.3g} | {c['verdict']} |")
    open(os.path.join(ROOT, "reports", name + ".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
