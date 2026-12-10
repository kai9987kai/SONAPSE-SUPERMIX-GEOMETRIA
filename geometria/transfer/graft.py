"""State grafting between heterogeneous systems on the PICO GridWorld (Milestone 4).

Sources expose a state vector after each observation; receivers are frozen GRU policies whose hidden state can be
overwritten. Protocol (RuxyTrace-style, artificial systems only):
  1. paired data: the receiver acts closed-loop on `train` layouts; every source processes the SAME observation stream
     (and, for the algorithmic mapper, the receiver's executed actions); record (source state, receiver state) pairs.
  2. fit an adapter source -> receiver hidden state on those pairs (receiver frozen; only the adapter is trained).
  3. on `dev` layouts the receiver acts normally until step t*, its memory is then replaced, and the episode continues.
Conditions: intact (no intervention), wipe (receiver state set to zero: receiver-only control), graft with each adapter,
graft from a mismatched episode (correctly fitted adapter, wrong source episode), and adapter controls.
If grafting helps only when the source episode matches, the information came from the source state.
"""
from __future__ import annotations

import numpy as np

from ..baselines.ascent_vendor.env import GridWorld
from ..baselines.ascent_vendor.experts import MapperExpert
from ..baselines.ascent_vendor.policy import GRUAgent


class GRUSource:
    def __init__(self, T, name):
        self.T, self.name = T, name
        self.dim = T["w_hh"].shape[1]

    def reset(self, B):
        self.ag = GRUAgent(self.T, self.name)
        self.ag.reset(B)

    def observe(self, obs):
        self.ag.step(obs)

    def commit(self, actions):
        pass

    def state(self):
        return self.ag.h.copy()


class MapperSource:
    """Non-neural source: egocentric crop of the MapperExpert's internal occupancy / resource map."""
    name, R = "mapper", 5
    dim = 2 * (2 * R + 1) ** 2

    def reset(self, B):
        self.ex = [MapperExpert() for _ in range(B)]

    def observe(self, obs):
        for e, o in zip(self.ex, obs):
            if 3 <= e.pos[0] < e.span - 3 and 3 <= e.pos[1] < e.span - 3:
                e.observe(o)

    def commit(self, actions):
        for e, a in zip(self.ex, actions):
            e.commit(int(a))

    def state(self):
        R = self.R
        out = np.zeros((len(self.ex), self.dim), np.float32)
        for i, e in enumerate(self.ex):
            y, x = e.pos
            m = e.map[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1].astype(np.float32)
            r = e.res[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1].astype(np.float32)
            M = np.full((2 * R + 1, 2 * R + 1), -1.0, np.float32); Rr = np.zeros_like(M)
            M[:m.shape[0], :m.shape[1]] = m; Rr[:r.shape[0], :r.shape[1]] = r
            out[i] = np.concatenate([M.ravel(), Rr.ravel()])
        return out


def run(receiver_T, sources, seeds, graft_at=None, graft_fn=None, collect=False):
    """Closed-loop run of a frozen GRU receiver. If graft_at is set, at that step (after the observation has been
    processed by the sources and BEFORE the receiver processes it) the receiver's hidden state is replaced by
    graft_fn({source_name: states}) for episodes still running. Returns success and optionally paired states."""
    envs = [GridWorld(int(s)) for s in seeds]
    B = len(envs)
    rec = GRUAgent(receiver_T, "receiver")
    rec.reset(B)
    for s in sources:
        s.reset(B)
    pairs = {s.name: [] for s in sources}
    pairs["receiver"] = []
    for t in range(max(e.max_steps for e in envs)):
        alive = [i for i, e in enumerate(envs) if not e.done]
        if not alive:
            break
        obs = np.stack([e.obs() for e in envs])
        if graft_at is not None and t == graft_at:
            st = {s.name: s.state() for s in sources}  # states after observations 0..t-1
            new = graft_fn(st)
            rec.h[alive] = new[alive]
        if collect:
            for s in sources:
                pairs[s.name].append(s.state()[alive])
            pairs["receiver"].append(rec.h[alive].copy())
        for s in sources:
            s.observe(obs)
        a = rec.step(obs)
        for s in sources:
            s.commit(a)
        for i in alive:
            envs[i].step(int(a[i]))
    succ = np.array([e.success for e in envs], bool)
    if collect:
        return succ, {k: np.concatenate(v) for k, v in pairs.items() if v}
    return succ
