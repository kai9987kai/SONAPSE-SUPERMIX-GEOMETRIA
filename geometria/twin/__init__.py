"""Twin-Lab style sharded campaigns (directive §29; design borrowed from kai9987kai/SONAPSE-Twin-Lab's worker.cjs).

A campaign is a deterministic list of independent jobs. `plan` shows which shard runs which job, `run` executes one
shard on this machine (one CPU worker per machine, no pooling across machines), writing one receipt per job
atomically and skipping receipts that already exist and verify; `merge` validates a set of receipts (same campaign
and config hash, each receipt's own SHA-256, no duplicates, nothing missing) and writes a combined report.
No server, account or network is involved: copy receipt files between machines by any means.

    python -m geometria.twin plan  m5a --shards 2
    python -m geometria.twin run   m5a --shard 0 --shards 2 [--steps 300]
    python -m geometria.twin merge m5a results/twin/m5a/*.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _m5a(steps=0, seeds=5):
    m = _load("experiments/m5_order_recurrence.py")
    jobs = [(arm, s, False, steps) for s in range(seeds) for arm in m.ARMS]
    cfg = {"experiment": "m5a", "train": m.TRAIN, "eval_delays": m.EVAL_DELAYS, "steps_override": steps, "seeds": seeds}
    return m.job, jobs, cfg


CAMPAIGNS = {"m5a": _m5a}


def chash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def key(job):
    return "-".join(str(x) for x in job)


def plan(campaign, shards, **kw):
    _, jobs, cfg = CAMPAIGNS[campaign](**kw)
    return {"campaign": campaign, "config_hash": chash(cfg), "shards": {s: [key(j) for i, j in enumerate(jobs) if i % shards == s] for s in range(shards)}}


def _receipt_ok(path, cfg_hash):
    try:
        r = json.load(open(path))
    except (OSError, ValueError):
        return False
    body = {k: v for k, v in r.items() if k != "sha256"}
    return r.get("config_hash") == cfg_hash and r.get("sha256") == chash(body)


def run(campaign, shard, shards, outdir=None, **kw):
    fn, jobs, cfg = CAMPAIGNS[campaign](**kw)
    h = chash(cfg)
    outdir = outdir or os.path.join(ROOT, "results", "twin", campaign + (f"-steps{kw['steps']}" if kw.get("steps") else ""))
    os.makedirs(outdir, exist_ok=True)
    done = []
    for i, j in enumerate(jobs):
        if i % shards != shard:
            continue
        path = os.path.join(outdir, key(j) + ".json")
        if os.path.exists(path) and _receipt_ok(path, h):
            done.append((key(j), "skipped (valid receipt)"))
            continue
        t0 = time.time()
        res = fn(j)
        body = {"campaign": campaign, "config_hash": h, "job": key(j), "shard": shard, "shards": shards, "result": res,
                "host": platform.node(), "python": sys.version.split()[0], "wall_s": round(time.time() - t0, 2)}
        body["sha256"] = chash(body)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(body, f, indent=1)
        os.replace(tmp, path)  # atomic: an interrupted job leaves no receipt and is simply re-run
        done.append((key(j), "ran"))
    return done


def merge(campaign, files, out=None, **kw):
    _, jobs, cfg = CAMPAIGNS[campaign](**kw)
    h = chash(cfg)
    want = {key(j) for j in jobs}
    seen, errors, results = {}, [], []
    for p in files:
        r = json.load(open(p))
        body = {k: v for k, v in r.items() if k != "sha256"}
        if r.get("sha256") != chash(body):
            errors.append(f"{p}: receipt hash mismatch")
        elif r.get("config_hash") != h:
            errors.append(f"{p}: different campaign configuration")
        elif r["job"] not in want:
            errors.append(f"{p}: job {r['job']} not in campaign")
        elif r["job"] in seen:
            errors.append(f"{p}: duplicate of {seen[r['job']]}")
        else:
            seen[r["job"]] = p
            results.append(r)
    missing = sorted(want - set(seen))
    rep = {"campaign": campaign, "config_hash": h, "complete": not missing and not errors, "missing": missing,
           "errors": errors, "hosts": sorted({r["host"] for r in results}), "results": [r["result"] for r in results]}
    if out:
        json.dump(rep, open(out, "w"), indent=1)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geometria.twin")
    ap.add_argument("action", choices=["plan", "run", "merge"])
    ap.add_argument("campaign", choices=sorted(CAMPAIGNS))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    kw = {"steps": a.steps, "seeds": a.seeds}
    if a.action == "plan":
        print(json.dumps(plan(a.campaign, a.shards, **kw), indent=1))
    elif a.action == "run":
        for k, s in run(a.campaign, a.shard, a.shards, a.out, **kw):
            print(k, s, flush=True)
    else:
        rep = merge(a.campaign, a.files, a.out, **kw)
        print(json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=1))
        return 0 if rep["complete"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
