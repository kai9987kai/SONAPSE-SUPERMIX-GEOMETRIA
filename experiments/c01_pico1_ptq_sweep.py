"""C01 (screening): post-training compression of the PICO-1 teacher vs. distilled small students at similar bytes.

    python experiments/c01_pico1_ptq_sweep.py [--n 512]

Writes reports/c01_pico1_ptq_sweep.json and .md, and appends evidence records to evidence/runs/campaign-c.jsonl.
Split: `dev` (seeds 1,000,000-1,000,511), a selection split. Not a held-out test.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geometria.baselines import provenance, rollout
from geometria.baselines.ascent_vendor.policy import GRUAgent
from geometria.baselines.ascent_vendor.stats import wilson
from geometria.compression import pico_sweep
from geometria.evidence.records import Run, ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=512); a = ap.parse_args()
teacher = provenance.artifact("pico1_teacher.pico", offline=True)
out = pico_sweep.main(teacher, split="dev", n=a.n, record=True)
sd = rollout.seeds("dev", a.n)
students = []
with Run("campaign-c", "small-student-reference-on-dev", config={"split": "dev", "n": a.n,
         "models": ["pico_student_sub5kb.pico", "ascent_micro14_2k5.pico", "ascent_core28_5k.pico", "ascent_plus52_10k.pico"]},
         split="dev", status="screening", limitations=["dev split; these students were selected by ASCENT using dev/validation"]) as run:
    for nm in run.record["config"]["models"]:
        p = provenance.artifact(nm, offline=False)
        s = rollout.run(GRUAgent.from_file(p), sd)["success"]
        students.append({"model": nm, "bytes": os.path.getsize(p), "wins": int(s.sum()), "n": len(sd),
                         "success": float(s.mean()), "wilson95": wilson(int(s.sum()), len(sd))})
    run.results = {"students": students}
res = {"compression": out["summary"], "students": students}
os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "reports", "c01_pico1_ptq_sweep.json"), "w"), indent=1, default=str)
L = ["| Variant | File bytes | Matrix bits/weight | Success (dev, n=%d) | 95%% CI | rel. error w_hh |" % a.n, "|---|---:|---:|---:|---|---:|"]
for r in out["summary"]["rows"]:
    ci = "[%.1f, %.1f]" % (100 * r["wilson95"][0], 100 * r["wilson95"][1])
    bpw = "%.3f" % r["effective_bpw_matrices"] if "effective_bpw_matrices" in r else "4 (+scales)"
    re_ = "%.3f" % r["reconstruction"]["w_hh"]["rel_err"] if "reconstruction" in r else "0"
    L.append("| %s | %s | %s | %.1f%% | %s | %s |" % (r["method"], format(r["bytes"], ","), bpw, 100 * r["success"], ci, re_))
L += ["", "| Distilled student (reference) | File bytes | Success (dev) | 95% CI |", "|---|---:|---:|---|"]
for s in students:
    L.append("| %s | %s | %.1f%% | [%.1f, %.1f] |" % (s["model"], format(s["bytes"], ","), 100 * s["success"], 100 * s["wilson95"][0], 100 * s["wilson95"][1]))
open(os.path.join(ROOT, "reports", "c01_pico1_ptq_sweep.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
