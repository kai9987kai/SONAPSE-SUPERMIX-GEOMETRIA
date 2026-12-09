"""Non-neural baselines.

MapperExpert: vendored from SONAPSE-PICO experts.py (Kai Piper, MIT). NON-privileged: same information as the
policy (egocentric views + own action history). Dead-reckons a 41x41 map, goes to nearest known resource, else the
nearest frontier. Persistent state: int8[41,41] map + bool[41,41] resources = 3,362 bytes (+ position).
OracleBFS: PRIVILEGED (sees full map). Upper reference only, never an ordinary agent.
RandomPolicy / HeuristicPolicy: trivial lower baselines.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .env import ACTIONS


def _bfs_first_action(passable, start, is_target):
    H, W = passable.shape
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c != start and is_target(c):
            while prev[c] != start:
                c = prev[c]
            d = (c[0] - start[0], c[1] - start[1])
            return int(np.where((ACTIONS == d).all(1))[0][0])
        for dy, dx in ACTIONS:
            n = (c[0] + dy, c[1] + dx)
            if 0 <= n[0] < H and 0 <= n[1] < W and n not in prev and passable[n]:
                prev[n] = c
                q.append(n)
    return None


class MapperExpert:
    state_bytes = 41 * 41 * 2 + 8

    def __init__(self, view=2, span=41, seed=0):
        self.view, self.span = view, span
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.map = -np.ones((self.span, self.span), np.int8)
        self.res = np.zeros((self.span, self.span), bool)
        self.pos = (self.span // 2, self.span // 2)
        self.pending = None

    def observe(self, obs):
        v = self.view
        W = 2 * v + 1
        o = obs[: 2 * W * W].reshape(2, W, W)
        if self.pending is not None:
            dy, dx = ACTIONS[self.pending]
            n = (self.pos[0] + dy, self.pos[1] + dx)
            if self.map[n] != 1:
                self.pos = n
            self.pending = None
        y0, x0 = self.pos[0] - v, self.pos[1] - v
        self.map[y0:y0 + W, x0:x0 + W] = o[0].astype(np.int8)
        self.res[y0:y0 + W, x0:x0 + W] = o[1] > 0.5
        self.res[self.pos] = False

    def act(self):
        free = self.map == 0
        a = None
        if self.res.any():
            a = _bfs_first_action(free, self.pos, lambda c: self.res[c])
        if a is None:
            unk = self.map == -1

            def frontier(c):
                y, x = c
                return unk[y - 1:y + 2, x - 1:x + 2].any()
            a = _bfs_first_action(free, self.pos, frontier)
        if a is None:
            a = int(self.rng.integers(4))
        return a

    def commit(self, a):
        self.pending = a


class BatchExpert:
    """Batched adapter with the streaming policy API (reset(B) / step(obs[B,55]) -> actions)."""
    name = "mapper_expert"

    def __init__(self, seed=0):
        self.seed = seed

    def reset(self, batch=1):
        self.ex = [MapperExpert(seed=self.seed + i) for i in range(batch)]

    def step(self, obs):
        out = np.zeros(len(obs), int)
        for i, (e, o) in enumerate(zip(self.ex, obs)):
            if not (3 <= e.pos[0] < e.span - 3 and 3 <= e.pos[1] < e.span - 3):
                continue  # only reachable after the episode ended (env frozen, actions not executed)
            e.observe(o)
            a = e.act()
            e.commit(a)
            out[i] = a
        return out


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.seed = seed

    def reset(self, batch=1):
        self.rng = np.random.default_rng(self.seed)

    def step(self, obs):
        return self.rng.integers(0, 4, len(obs))


class HeuristicPolicy:
    """Memoryless: step toward the nearest visible resource (Manhattan, avoiding adjacent walls), else continue
    the last action if not blocked, else a random unblocked action. No map memory."""
    name = "heuristic"

    def __init__(self, seed=0):
        self.seed = seed

    def reset(self, batch=1):
        self.rng = np.random.default_rng(self.seed)

    def step(self, obs):
        out = np.zeros(len(obs), int)
        for b, x in enumerate(obs):
            o = x[:50].reshape(2, 5, 5)
            walls, res = o[0] > 0.5, o[1] > 0.5
            nbr = [walls[1, 2], walls[3, 2], walls[2, 1], walls[2, 3]]
            open_a = [a for a in range(4) if not nbr[a]] or [0, 1, 2, 3]
            pts = np.argwhere(res)
            a = None
            if len(pts):
                d = np.abs(pts - 2).sum(1)
                ty, tx = pts[np.argmin(d)] - 2
                cand = ([0] if ty < 0 else [1] if ty > 0 else []) + ([2] if tx < 0 else [3] if tx > 0 else [])
                cand = [c for c in cand if c in open_a]
                if cand:
                    a = cand[0]
            if a is None:
                la = int(np.argmax(x[50:54])) if x[50:54].max() > 0.5 else -1
                a = la if la in open_a and self.rng.random() < 0.7 else int(self.rng.choice(open_a))
            out[b] = a
        return out


class OracleBFS:
    """PRIVILEGED upper bound: needs the env objects."""
    name = "oracle_bfs_privileged"
    privileged = True

    def act(self, env):
        a = _bfs_first_action(~env.walls, env.pos, lambda c: c in env.res)
        return 0 if a is None else a
