"""GEOMETRIA command-line interface. Only implemented, tested commands are listed here.

    geometria doctor
    geometria registry scan PATH [PATH ...] [--out FILE]
    geometria baseline reproduce [--offline] [--quick] [--record]
    geometria geometry check
    geometria geometry benchmark [--seq 256] [--d 64]
    geometria compress MODEL.pico [--methods ...] [--split dev] [--n 256] [--record]
    geometria inspect FILE.gmtr
    geometria evidence list CAMPAIGN
Planned commands from the directive (align, transfer, biology, connectome, world, train, ablate, export, parity,
profile, campaign, report, dashboard) are NOT implemented yet; see docs/STATUS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def cmd_doctor(a):
    from .baselines import provenance
    from .evidence.records import git_state, hardware, runtime_versions
    import shutil
    rep = {"hardware": hardware(), "runtime_versions": runtime_versions(), "git": git_state(),
           "vendor_hashes_ok": all(v["ok"] for v in provenance.verify_vendor().values()),
           "artifacts_present": {k: os.path.exists(os.path.join(provenance.ART, k)) for k in provenance.ARTIFACTS},
           "free_disk_bytes": shutil.disk_usage(provenance.ROOT).free}
    print(json.dumps(rep, indent=1))
    return 0 if rep["vendor_hashes_ok"] else 1


def cmd_registry(a):
    from .registry import scan
    reg = scan.scan(a.paths)
    if a.out:
        scan.write(reg, a.out)
        print(f"wrote {a.out}: {len(reg['repositories'])} repositories")
    else:
        print(json.dumps(reg, indent=1))
    return 0


def cmd_baseline(a):
    from .baselines.reproduce import reproduce
    if a.record:
        from .evidence.records import Run
        with Run("campaign-a", "baseline-reproduce", config={"offline": a.offline, "quick": a.quick},
                 split="historical", status="completed" if not a.quick else "screening") as run:
            r = reproduce(offline=a.offline, quick=a.quick)
            run.results = {"counts": r["counts"], "match": r["match"], "all_match": r["all_match"],
                           "reference": r["reference"], "directive_discrepancies": r["directive_discrepancies"]}
    else:
        r = reproduce(offline=a.offline, quick=a.quick)
    print(json.dumps({k: r[k] for k in ("match", "all_match", "reference")}, indent=1))
    print("ALL HISTORICAL COUNTS REPRODUCED" if r["all_match"] else ("QUICK MODE (no match check)" if a.quick else "MISMATCH"))
    return 0 if (r["all_match"] or a.quick) else 1


def cmd_geometry(a):
    if a.sub == "check":
        from .geometry import checks
        res = checks.run_all()
        print(json.dumps(res, indent=1))
        return 0 if all(v["ok"] for v in res.values()) else 1
    from .geometry import bench
    print(json.dumps(bench.run(seq=a.seq, d=a.d), indent=1))
    return 0


def cmd_compress(a):
    from .compression import pico_sweep
    out = pico_sweep.main(a.model, methods=a.methods, split=a.split, n=a.n, record=a.record, outdir=a.outdir)
    print(json.dumps(out["summary"], indent=1))
    return 0


def cmd_inspect(a):
    from .formats import gmtr
    data = open(a.file, "rb").read()
    gmtr.parse(data)
    print(json.dumps(gmtr.byte_report(data), indent=1))
    return 0


def cmd_evidence(a):
    from .evidence.records import read
    for r in read(a.campaign):
        print(r["experiment_id"], r["name"], r["status"], r.get("duration_s"), "s")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="geometria")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("doctor").set_defaults(f=cmd_doctor)
    p = sp.add_parser("registry")
    p.add_argument("action", choices=["scan"])
    p.add_argument("paths", nargs="+")
    p.add_argument("--out")
    p.set_defaults(f=cmd_registry)
    p = sp.add_parser("baseline")
    p.add_argument("action", choices=["reproduce"])
    p.add_argument("--offline", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--record", action="store_true", help="append an evidence record (evidence/runs/campaign-a.jsonl)")
    p.set_defaults(f=cmd_baseline)
    p = sp.add_parser("geometry")
    p.add_argument("sub", choices=["check", "benchmark"])
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--d", type=int, default=64)
    p.set_defaults(f=cmd_geometry)
    p = sp.add_parser("compress")
    p.add_argument("model")
    p.add_argument("--methods", nargs="*", default=None)
    p.add_argument("--split", default="dev", choices=["dev", "validation"])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--outdir", default=None)
    p.add_argument("--record", action="store_true")
    p.set_defaults(f=cmd_compress)
    p = sp.add_parser("inspect")
    p.add_argument("file")
    p.set_defaults(f=cmd_inspect)
    p = sp.add_parser("evidence")
    p.add_argument("action", choices=["list"])
    p.add_argument("campaign")
    p.set_defaults(f=cmd_evidence)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
