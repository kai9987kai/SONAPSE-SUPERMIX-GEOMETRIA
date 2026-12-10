"""Milestone 4: cross-architecture state grafting with adapters and controls. See docs/BENCHMARK_PROTOCOL.md.

    python experiments/m4_latent_transfer.py [--n-train 512] [--n-dev 512] [--t 20]
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_m2gru(path):
    import torch
    sd = torch.load(path, map_location="cpu")
    g = lambda k: sd[k].numpy().astype(np.float32)  # noqa: E731
    return {"w_ih": g("cell.weight_ih"), "w_hh": g("cell.weight_hh"), "b_ih": g("cell.bias_ih")[None],
            "b_hh": g("cell.bias_hh")[None], "head_w": g("head.weight"), "head_b": g("head.bias")[None]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=512); ap.add_argument("--n-dev", type=int, default=512)
    ap.add_argument("--t", type=int, default=20)
    ap.add_argument("--split", default="dev", choices=["dev", "validation"], help="validation = M4-C confirmatory run")
    ap.add_argument("--plan", default=None, help='JSON receiver -> sources, e.g. \'{"m2gru": ["mapper"]}\'')
    a = ap.parse_args()
    sfx = "" if a.split == "dev" else "_confirm_" + a.split
    from geometria.baselines import provenance, rollout
    from geometria.baselines.ascent_vendor import pico
    from geometria.evaluation.stats import mcnemar_counts
    from geometria.evidence.records import Run
    from geometria.transfer import adapters as AD
    from geometria.transfer.graft import GRUSource, MapperSource, run
    P = lambda n: {k: np.asarray(v, np.float32) for k, v in pico.load(provenance.artifact(n, offline=False))[1].items()}  # noqa: E731
    models = {"pico1": P("pico1_teacher.pico"), "core28": P("ascent_core28_5k.pico"),
              "m2gru": load_m2gru(os.path.join(ROOT, "artifacts", "m2", "A_gru_s0.pt"))}
    tr, dv = rollout.seeds("train", a.n_train), rollout.seeds(a.split, a.n_dev)
    plan = {"m2gru": ["pico1", "mapper", "core28", "pico1+mapper"], "core28": ["pico1", "mapper", "m2gru"]}
    if a.plan:
        plan = json.loads(a.plan)
    ad_names = ["ridge", "procrustes", "cca", "mlp", "binary", "random", "zero", "shuffled"]
    cfg = {"plan": plan, "adapters": ad_names, "n_train": a.n_train, "n_eval": a.n_dev, "eval_split": a.split, "graft_step": a.t}
    out = {"config": cfg, "receivers": {}}
    with Run("campaign-d", "m4-state-grafting" + sfx.replace("_", "-"), config=cfg, split=a.split, status="screening" if a.split == "dev" else "completed",
             limitations=["one receiver checkpoint per architecture", "one adapter fitting seed", "single task"]) as ev:
        for recv, srcs in plan.items():
            base_src = sorted({s for x in srcs for s in x.split("+")})
            mk = lambda: [MapperSource() if s == "mapper" else GRUSource(models[s], s) for s in base_src]  # noqa: E731
            _, pairs_tr = run(models[recv], mk(), tr, collect=True)
            _, pairs_dv = run(models[recv], mk(), dv, collect=True)
            intact = run(models[recv], mk(), dv)
            wipe = run(models[recv], mk(), dv, graft_at=a.t, graft_fn=lambda st: np.zeros((len(dv), models[recv]["w_hh"].shape[1]), np.float32))
            R = {"intact": float(intact.mean()), "wipe": float(wipe.mean()), "n": len(dv), "sources": {}}
            for src in srcs:
                parts = src.split("+")
                S_tr = np.concatenate([pairs_tr[p] for p in parts], 1); S_dv = np.concatenate([pairs_dv[p] for p in parts], 1)
                res = {}
                for an in ad_names:
                    ad = AD.ADAPTERS[an]().fit(S_tr, pairs_tr["receiver"], np.random.default_rng(0))
                    gf = lambda st, ad=ad: ad(np.concatenate([st[p] for p in parts], 1))  # noqa: E731
                    s = run(models[recv], mk(), dv, graft_at=a.t, graft_fn=gf)
                    res[an] = {"success": float(s.mean()), "dev_state_r2": AD.r2(ad(S_dv), pairs_dv["receiver"]),
                               "adapter_bytes": int(ad.n_bytes()), "vs_wipe_p": mcnemar_counts(int((wipe & ~s).sum()), int((~wipe & s).sum())),
                               "_succ": s}
                rid = AD.ADAPTERS["ridge"]().fit(S_tr, pairs_tr["receiver"])
                gm = lambda st: np.roll(rid(np.concatenate([st[p] for p in parts], 1)), 1, axis=0)  # noqa: E731
                sm = run(models[recv], mk(), dv, graft_at=a.t, graft_fn=gm)
                res["mismatch_episode"] = {"success": float(sm.mean()), "_succ": sm}
                g = res["ridge"]["_succ"]
                dw = 100 * (g.mean() - wipe.mean()); dm = 100 * (g.mean() - sm.mean())
                pw = mcnemar_counts(int((wipe & ~g).sum()), int((~wipe & g).sum()))
                pm = mcnemar_counts(int((sm & ~g).sum()), int((~sm & g).sum()))
                gz = res["zero"]["_succ"]
                res["verdict_mean_state_control"] = {"ridge_minus_zero_pp": 100 * (g.mean() - gz.mean()),
                                                     "p_vs_zero": mcnemar_counts(int((gz & ~g).sum()), int((~gz & g).sum()))}
                res["verdict"] = {"ridge_minus_wipe_pp": dw, "p_vs_wipe": pw, "ridge_minus_mismatch_pp": dm, "p_vs_mismatch": pm,
                                  "transfer_demonstrated": bool(dw >= 5 and dm >= 5 and pw < 0.01 and pm < 0.01),
                                  "recovery_fraction": float((g.mean() - wipe.mean()) / max(intact.mean() - wipe.mean(), 1e-9))}
                for v in res.values():
                    if isinstance(v, dict):
                        v.pop("_succ", None)
                R["sources"][src] = res
                print(recv, src, {k: round(v["success"], 3) for k, v in res.items() if "success" in v}, res["verdict"], flush=True)
            out["receivers"][recv] = R
        ev.results = out["receivers"]
    json.dump(out, open(os.path.join(ROOT, "reports", f"m4_latent_transfer{sfx}.json"), "w"), indent=1)
    L = []
    for recv, R in out["receivers"].items():
        L += [f"### Receiver `{recv}` ({a.split} n={R['n']}): intact {100*R['intact']:.1f}%, wipe at step {a.t} {100*R['wipe']:.1f}%", "",
              "| Source | " + " | ".join(ad_names) + " | mismatch | ridge R² | binary bytes | Transfer demonstrated | ridge − zero (pp, p) |",
              "|---|" + "---:|" * (len(ad_names) + 3) + "---|---|"]
        for src, res in R["sources"].items():
            L.append(f"| {src} | " + " | ".join(f"{100*res[x]['success']:.1f}" for x in ad_names) +
                     f" | {100*res['mismatch_episode']['success']:.1f} | {res['ridge']['dev_state_r2']:.2f} | {res['binary']['adapter_bytes']:,} | "
                     f"{'yes' if res['verdict']['transfer_demonstrated'] else 'no'} (recovery {res['verdict']['recovery_fraction']:.2f}) | "
                     f"{res['verdict_mean_state_control']['ridge_minus_zero_pp']:+.1f}, {res['verdict_mean_state_control']['p_vs_zero']:.2g} |")
        L.append("")
    open(os.path.join(ROOT, "reports", f"m4_latent_transfer{sfx}.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
