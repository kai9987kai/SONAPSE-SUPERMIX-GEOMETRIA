"""Batched closed-loop rollouts on the vendored PICO GridWorld.

Semantics are copied from SONAPSE-PICO-ASCENT `rollout.run` (81e0e51): every environment produces an observation at
every step, including finished ones, because observation noise consumes the layout RNG; this is required to
reproduce historical counts bit-for-bit. Only the default variant is supported here.
"""
from __future__ import annotations

import numpy as np

from .ascent_vendor.env import GridWorld

# Seed ranges. Historical ranges reproduce earlier reports only (publicly examined; not evidence of generalisation).
SPLITS = {
    "train": (10_000, 900_000),
    "dev": (1_000_000, 1_000_512),
    "validation": (1_500_000, 1_501_024),
    "hist_test0_200": (2_000_000, 2_000_200),
    "hist_test0p100k_128": (2_100_000, 2_100_128),
    "hist_replay_200": (2_100_000, 2_100_200),
    "hist_fresh_256": (2_473_000, 2_473_256),
    # GEOMETRIA's own held-out set. Never used for training or selection; opened only for frozen finalists.
    # Chosen outside every range used by SONAPSE-PICO, -PICO2 and -PICO-ASCENT (see docs/BENCHMARK_PROTOCOL.md).
    "geometria_locked": (7_300_000, 7_304_096),
}
SELECTION_ALLOWED = {"train", "dev", "validation"}


def seeds(split: str, n: int | None = None):
    a, b = SPLITS[split]
    s = np.arange(a, b)
    return s if n is None else s[:n]


def run(policy, seed_list, noise=0.0, record_actions=False, max_steps=None):
    envs = [GridWorld(int(s), noise=noise) for s in seed_list]
    if max_steps is not None:
        for e in envs:
            e.max_steps = max_steps
    B = len(envs)
    privileged = getattr(policy, "privileged", False)
    if not privileged:
        policy.reset(B)
    actions = [[] for _ in range(B)]
    decisions = 0
    for _ in range(max(e.max_steps for e in envs)):
        alive = [i for i, e in enumerate(envs) if not e.done]
        if not alive:
            break
        if privileged:
            acts = {i: policy.act(envs[i]) for i in alive}
        else:
            obs = np.stack([e.obs() for e in envs])
            a = policy.step(obs)
            acts = {i: int(a[i]) for i in alive}
        for i in alive:
            envs[i].step(acts[i])
            decisions += 1
            if record_actions:
                actions[i].append(acts[i])
    out = {"seed": np.array([e.seed for e in envs]), "success": np.array([e.success for e in envs], bool),
           "collected": np.array([e.collected for e in envs]), "steps": np.array([e.t for e in envs]),
           "decisions": decisions}
    if record_actions:
        out["actions"] = ["".join("UDLR"[a] for a in acts) for acts in actions]
    return out
