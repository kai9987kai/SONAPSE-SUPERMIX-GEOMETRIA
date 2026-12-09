"""Campaign A: reproduce released PICO baselines from pinned artifacts with the vendored code.

Expected counts are the ones SONAPSE-PICO-ASCENT verified against the original reports (reproduce.py, 81e0e51).
"""
from __future__ import annotations

import json

from . import provenance, rollout
from .ascent_vendor import pico
from .ascent_vendor.experts import BatchExpert, OracleBFS, RandomPolicy
from .ascent_vendor.filters import FilteredAgent, OriginalGate
from .ascent_vendor.policy import GRUAgent
from .ascent_vendor.stats import wilson

EXPECTED = {
    "pico1_teacher.pico": {"hist_test0_200": 166, "hist_fresh_256_clean": 201, "hist_fresh_256_noise05": 24,
                           "hist_fresh_256_noise05_gated": 187},
    "pico_student_sub5kb.pico": {"hist_test0_200": 92, "hist_test0p100k_128": 77, "hist_fresh_256_clean": 141,
                                 "hist_fresh_256_noise05": 35, "hist_fresh_256_noise05_gated": 121},
}
# Values stated in the GEOMETRIA directive that do not match the pinned sources (kept, not silently corrected):
DIRECTIVE_DISCREPANCIES = [
    {"claim": "Clean TEST0 success 201/242 (~83%)",
     "finding": "No 242-episode set exists in the pinned sources. 201 is the teacher's count on the 256-layout "
                "fresh set (seeds 2,473,000-2,473,255) = 78.5%; on TEST0 (200 layouts from 2,000,000) it is 166/200 "
                "= 83.0%. The directive appears to mix the two."},
    {"claim": "Approximately 219,092 parameters",
     "finding": "The released tensors hold 241,412 values (dense GRU 768x55 + 768x256 + 2x768 biases + 4x256 head "
                "+ 4). ASCENT reached the same conclusion; 219,092 matches no identified subset."},
    {"claim": "28.41-fold reduction (129,896 / 4,572)", "finding": "129,896 / 4,572 = 28.41 (file bytes); confirmed."},
]


def counts_for(agent_factory, name, quick=False):
    out = {}
    fs = rollout.seeds("hist_fresh_256", 32 if quick else None)
    t0 = rollout.seeds("hist_test0_200", 32 if quick else None)
    out["hist_test0_200"] = int(rollout.run(agent_factory(), t0)["success"].sum())
    if name == "pico_student_sub5kb.pico":
        out["hist_test0p100k_128"] = int(rollout.run(agent_factory(), rollout.seeds("hist_test0p100k_128", 32 if quick else None))["success"].sum())
    out["hist_fresh_256_clean"] = int(rollout.run(agent_factory(), fs)["success"].sum())
    out["hist_fresh_256_noise05"] = int(rollout.run(agent_factory(), fs, noise=0.05)["success"].sum())
    out["hist_fresh_256_noise05_gated"] = int(rollout.run(FilteredAgent(agent_factory(), OriginalGate()), fs, noise=0.05)["success"].sum())
    return out


def reproduce(offline=False, quick=False) -> dict:
    res = {"vendor": provenance.verify_vendor(), "artifacts": {}, "counts": {}, "match": {},
           "directive_discrepancies": DIRECTIVE_DISCREPANCIES, "quick": quick}
    for name in EXPECTED:
        try:
            p = provenance.artifact(name, offline=offline)
        except provenance.ArtifactError as e:
            res["artifacts"][name] = {"error": str(e)}
            continue
        data = open(p, "rb").read()
        hdr, T = pico.parse(data)
        res["artifacts"][name] = {"bytes": len(data), "sha256": provenance.ARTIFACTS[name]["sha256"],
                                  "params_exact": pico.param_count(T), "model": hdr.get("model"),
                                  "breakdown": pico.size_breakdown(data)}
        c = counts_for(lambda: GRUAgent(T, name), name, quick)
        res["counts"][name] = {k: {"wins": v, "n": (32 if quick else (200 if "test0_200" in k else 128 if "128" in k else 256)),
                                   "wilson95": wilson(v, 32 if quick else (200 if "test0_200" in k else 128 if "128" in k else 256))}
                               for k, v in c.items()}
        if not quick:
            res["match"][name] = {k: c.get(k) == v for k, v in EXPECTED[name].items()}
    fs = rollout.seeds("hist_fresh_256", 32 if quick else None)
    res["reference"] = {
        "mapper_expert_clean": int(rollout.run(BatchExpert(), fs)["success"].sum()),
        "oracle_bfs_clean": int(rollout.run(OracleBFS(), fs)["success"].sum()),
        "random_clean": int(rollout.run(RandomPolicy(), fs)["success"].sum()),
        "n": len(fs)}
    res["all_match"] = (not quick) and bool(res["match"]) and all(all(v.values()) for v in res["match"].values()) \
        and all(v["ok"] for v in res["vendor"].values())
    return res


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=1, default=str))
