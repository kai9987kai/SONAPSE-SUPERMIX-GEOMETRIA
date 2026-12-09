"""ASCENT Adaptive Sensory Consensus Engine (ASCE).

All filters see ONLY the deployed agent's observation stream (55 values). No map, true coordinates or noise labels.

* `OriginalGate`  - independent re-implementation of Gemini 4 Argon's invariant-gated EgoConsensusWrapper algorithm
  (village-world @5ed84a2, public/ego_consensus_eval.py, SHA-256 c7141d07...). That source carries no licence, so no
  code is copied; tests/test_filter_parity.py downloads the pinned original (hash-checked) and checks this
  implementation action-for-action and vector-for-vector. Persistent state as in the sparse C port by GPT-6.2 Astra:
  4,112 bytes (512 x 8-byte cells + position/flags), see runtimes/c99/asce_filter.c (`ASCE_ORIGINAL`).
* `CompactGate`   - ASCENT variant. Same gate (clean bypass until an invariant is violated), but the map memory is a
  T x T torus (dead-reckoned coordinates mod T) of saturating b-bit vote counters with majority-preserving halving
  on overflow (= exponentially decayed memory / controlled forgetting). Valid without aliasing when the reachable
  visible extent is <= T cells per axis (13x13 world: 15 <= 16).
"""
from __future__ import annotations

import numpy as np

from .env import ACTIONS

W, V = 5, 2


def _last_action(x):
    la = x[50:54]
    for a in range(4):
        if la[a] > 0.5:
            return a
    return -1


class OriginalGate:
    """horizon=60 is the v0.1/v0.2 filter (128-cell scratch grid, origin 64; C: 512-slot table, 4,112 B).
    horizon=120 (v0.3, `asce_original120`) widens the grid to 256 with origin 128, matching the C `orig120` build
    (1,024-slot table). Results are identical whenever an episode fits both; past the horizon both raise."""
    name = "asce_original"
    state_bytes = 4112  # sizeof(Filter) of the sparse C port (measured by runtimes/c99, see MEMORY_AUDIT)

    def __init__(self, horizon=60):
        if horizon not in (60, 120):
            raise ValueError("OriginalGate horizon must be 60 or 120")
        self.horizon = horizon
        if horizon == 120:
            self.name, self.state_bytes = "asce_original120", 8208  # 1,024 x 8 B slots + 16 B (C sizeof)

    def reset(self, batch=1):
        self.B = batch
        G = 128 if self.horizon == 60 else 256
        self.G, self.t = G, np.zeros(batch, np.int64)
        self.pos = np.full((batch, 2), G // 2, np.int64)
        self.ws = np.zeros((batch, G, G), np.float32)
        self.wc = np.zeros((batch, G, G), np.float32)
        self.rs = np.zeros((batch, G, G), np.float32)
        self.rc = np.zeros((batch, G, G), np.float32)
        self.vis = np.zeros((batch, G, G), bool)
        self.noisy = np.zeros(batch, bool)
        self.corrections = np.zeros(batch, int)

    def filter_one(self, b, x):
        self.t[b] += 1
        if self.t[b] > self.horizon:
            raise RuntimeError(f"{self.name}: episode longer than its {self.horizon}-step contract "
                               "(use asce_original120 / C build tag orig120)")
        o = x[:50].reshape(2, W, W)
        a = _last_action(x)
        if a >= 0:
            ny, nx = self.pos[b] + ACTIONS[a]
            wc = self.wc[b, ny, nx]
            is_wall = (self.ws[b, ny, nx] / wc >= 0.5) if wc > 0 else False
            if not is_wall:
                self.pos[b] = (ny, nx)
        ry, rx = self.pos[b]
        self.vis[b, ry, rx] = True
        sl = (b, slice(ry - V, ry + V + 1), slice(rx - V, rx + V + 1))
        ws, wc, rs, rc, vis = self.ws[sl], self.wc[sl], self.rs[sl], self.rc[sl], self.vis[sl]
        if o[0, 2, 2] > 0.5 or o[1, 2, 2] > 0.5:
            self.noisy[b] = True
        if not self.noisy[b]:
            with np.errstate(invalid="ignore", divide="ignore"):
                prev_w = (ws / wc >= 0.5).astype(np.float32)
                prev_r = (rs / rc >= 0.5).astype(np.float32)
            bad_w = (wc >= 1.0) & (np.abs(o[0] - prev_w) > 0.5)
            bad_r = (~vis) & (rc >= 1.0) & (np.abs(o[1] - prev_r) > 0.5)
            if bad_w.any() or bad_r.any():
                self.noisy[b] = True
        # vote update (views are written through to state)
        ws += o[0]
        wc += 1.0
        rs[:] = np.where(vis, 0.0, rs + o[1])
        rc[:] = np.where(vis, 100.0, rc + 1.0)
        ws[2, 2], wc[2, 2], rs[2, 2], rc[2, 2] = 0.0, 100.0, 0.0, 100.0
        if not self.noisy[b]:
            return x, False
        wall = (ws / wc >= 0.5).astype(np.float32)
        res = ((rs >= 1.5) & (rs / rc >= 0.35)).astype(np.float32)
        res = np.where(vis | (wall > 0.5), 0.0, res)
        wall[2, 2] = 0.0
        res[2, 2] = 0.0
        y = x.copy()
        y[:25] = wall.ravel()
        y[25:50] = res.ravel()
        self.corrections[b] += int((y[:50] != x[:50]).sum())
        return y, True

    def step(self, obs):
        obs = np.asarray(obs, np.float32)
        out = obs.copy()
        gates = np.zeros(len(obs), bool)
        for b in range(len(obs)):
            out[b], gates[b] = self.filter_one(b, obs[b])
        return out, gates


class CompactGate:
    """Torus-memory gate. wb/rb: wall/resource counter bits (each cell stores sum and count with that many bits).
    wb=1 stores only the latest observed wall bit + a known flag. rb=0 keeps no resource memory (resource channel is
    passed through, masked by visited cells and believed walls)."""

    def __init__(self, T=16, wb=4, rb=4, name=None):
        self.T, self.wb, self.rb = T, wb, rb
        self.name = name or f"asce_t{T}_w{wb}_r{rb}"

    @property
    def state_bytes(self):
        """Bit-packed persistent state, as laid out by the C implementation (asce_filter.c, ASCE_COMPACT)."""
        T2 = self.T * self.T
        wall_bits = 2 if self.wb == 1 else 2 * self.wb
        bits = T2 * (wall_bits + 2 * self.rb + 1)  # + visited bit
        return (bits + 7) // 8 + 4  # + y, x, noisy, t (one byte each)

    def reset(self, batch=1):
        T = self.T
        self.B = batch
        self.pos = np.zeros((batch, 2), np.int64)
        self.ws = np.zeros((batch, T, T), np.int16)
        self.wc = np.zeros((batch, T, T), np.int16)
        self.rs = np.zeros((batch, T, T), np.int16)
        self.rc = np.zeros((batch, T, T), np.int16)
        self.vis = np.zeros((batch, T, T), bool)
        self.noisy = np.zeros(batch, bool)
        self.corrections = np.zeros(batch, int)

    @staticmethod
    def _halve(s, c, cap, thr_num, thr_den):
        """When count reaches cap, halve sum and count keeping the side of the threshold s/c >= thr."""
        full = c >= cap
        if not full.any():
            return s, c
        above = s * thr_den >= c * thr_num
        c2 = (c + 1) // 2
        s_lo, s_hi = s // 2, (s + 1) // 2
        s2 = np.where(above, s_hi, s_lo)
        return np.where(full, s2, s), np.where(full, c2, c)

    def _wall_belief(self, ws, wc, vis):
        if self.wb == 1:
            return (~vis) & (wc > 0) & (ws > 0)
        return (~vis) & (wc > 0) & (2 * ws >= wc)

    def filter_one(self, b, x):
        T = self.T
        o = x[:50].reshape(2, W, W)
        a = _last_action(x)
        if a >= 0:
            ny, nx = (self.pos[b] + ACTIONS[a]) % T
            if not self._wall_belief(self.ws[b, ny, nx], self.wc[b, ny, nx], self.vis[b, ny, nx]):
                self.pos[b] = (ny, nx)
        ry, rx = self.pos[b]
        self.vis[b, ry, rx] = True
        iy = (ry + np.arange(-V, V + 1)) % T
        ix = (rx + np.arange(-V, V + 1)) % T
        g = np.ix_(iy, ix)
        ws, wc, rs, rc, vis = self.ws[b][g], self.wc[b][g], self.rs[b][g], self.rc[b][g], self.vis[b][g]
        ow, orr = (o[0] > 0.5).astype(np.int16), (o[1] > 0.5).astype(np.int16)
        if o[0, 2, 2] > 0.5 or o[1, 2, 2] > 0.5:
            self.noisy[b] = True
        if not self.noisy[b]:
            prev_w = self._wall_belief(ws, wc, vis)
            known_w = vis | (wc >= 1)
            bad_w = known_w & (ow != prev_w)
            if self.rb > 0:
                bad_r = (~vis) & (rc >= 1) & (orr != (2 * rs >= rc))
            else:
                bad_r = np.zeros_like(bad_w)
            if bad_w.any() or bad_r.any():
                self.noisy[b] = True
        # update
        if self.wb == 1:
            ws, wc = ow.copy(), np.ones_like(wc)
        else:
            cap = (1 << self.wb) - 1
            ws, wc = self._halve(ws, wc, cap, 1, 2)
            ws, wc = ws + ow, wc + 1
        if self.rb > 0:
            cap = (1 << self.rb) - 1
            rs, rc = self._halve(rs, rc, cap, 7, 20)
            rs, rc = np.where(vis, 0, rs + orr), np.where(vis, 0, rc + 1)
        self.ws[b][g], self.wc[b][g], self.rs[b][g], self.rc[b][g] = ws, wc, rs, rc
        if not self.noisy[b]:
            return x, False
        wall = self._wall_belief(ws, wc, vis)
        if self.rb > 0:
            res = (rs >= 2) & (20 * rs >= 7 * rc)
        else:
            res = orr > 0
        res = res & ~vis & ~wall
        wall[2, 2] = False
        res[2, 2] = False
        y = x.copy()
        y[:25] = wall.ravel().astype(np.float32)
        y[25:50] = res.ravel().astype(np.float32)
        self.corrections[b] += int((y[:50] != x[:50]).sum())
        return y, True

    def step(self, obs):
        obs = np.asarray(obs, np.float32)
        out = obs.copy()
        gates = np.zeros(len(obs), bool)
        for b in range(len(obs)):
            out[b], gates[b] = self.filter_one(b, obs[b])
        return out, gates


COMPACT_PRESETS = {
    # name: (T, wb, rb)  -> bytes (see state_bytes)
    "asce_c1060": (16, 8, 8),
    "asce_c548": (16, 4, 4),
    "asce_c420": (16, 3, 3),
    "asce_c292": (16, 2, 2),
    "asce_c164": (16, 2, 0),
    "asce_c100": (16, 1, 0),
    # v0.3 large-world presets (additive): a torus of side T cannot alias two cells whose dead-reckoned offsets
    # differ by less than T, so T >= world side removes wrap-around aliasing (13x13 default fits T=16).
    "asce_c854": (20, 4, 4),
    "asce_c2180": (32, 4, 4),
}


def make_filter(name: str | None):
    if name in (None, "none", "raw"):
        return None
    if name == "asce_original":
        return OriginalGate()
    if name == "asce_original120":
        return OriginalGate(120)
    if name in COMPACT_PRESETS:
        T, wb, rb = COMPACT_PRESETS[name]
        return CompactGate(T, wb, rb, name=name)
    raise KeyError(name)


class FilteredAgent:
    """Policy + sensory filter. Exposes gate statistics for the last episode batch."""

    def __init__(self, agent, filt):
        self.agent, self.filt = agent, filt
        self.name = f"{getattr(agent, 'name', 'agent')}+{getattr(filt, 'name', 'filter')}"

    def reset(self, batch=1):
        self.agent.reset(batch)
        if self.filt is not None:
            self.filt.reset(batch)
        self.last_gates = np.zeros(batch, bool)

    def step(self, obs):
        if self.filt is None:
            return self.agent.step(obs)
        y, g = self.filt.step(obs)
        self.last_gates = g
        self.last_filtered = y
        return self.agent.step(y)
