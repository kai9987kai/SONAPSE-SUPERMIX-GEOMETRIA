"""Sensory corruption models. Each acts only on the 50 binary map bits (2x5x5); action/pickup bits are never
corrupted (matching the original noise protocol). `p` is the level, in [0, 1]. Exact meaning per mechanism:

flip        each map bit independently inverted with probability p at every step (= original `noise`, but drawn
            from the separate corruption RNG stream).
burst       a two-state Markov burst process per episode: bursts start with probability p/4 per step and last
            8 steps on average (end prob 1/8); during a burst bits flip i.i.d. with probability 0.25; outside, clean.
            The level p is defined as 4x the per-step burst-start probability (it is NOT the bit-flip rate;
            stationary burst occupancy is (p/4)/(p/4 + 1/8) = 2p/(2p+1)).
sticky      temporally correlated noise: each of the 50 egocentric bit positions carries a persistent "stuck flip"
            state; a position becomes stuck with probability p/5 per step and un-sticks with probability 0.2,
            so the stationary stuck fraction is p/(1+p) ~= p for small p. Stuck positions are inverted.
dropout     missing features: with probability p per step the whole 50-bit map is replaced by zeros
            (intermittent sensor blackout).
featdrop    each map bit independently zeroed with probability p (partial sensor failure, one-sided).
stale       with probability p per step the agent receives the previous step's (already corrupted) map instead of
            the current one (delayed / stale observation).
bias        systematic one-sided bias: each 0 wall bit reads 1 with probability p (phantom walls) - resources untouched.
"""
from __future__ import annotations

import numpy as np


class Corruption:
    name = "base"

    def __init__(self, p: float):
        self.p = float(p)

    def reset(self, rng):
        self.rng = rng

    def apply(self, o, env):  # o: (2,5,5) float32 in {0,1}
        raise NotImplementedError


class Flip(Corruption):
    name = "flip"

    def apply(self, o, env):
        m = self.rng.random(o.shape) < self.p
        return np.where(m, 1 - o, o)


class Burst(Corruption):
    name = "burst"

    def reset(self, rng):
        super().reset(rng)
        self.on = False

    def apply(self, o, env):
        if self.on:
            if self.rng.random() < 1 / 8:
                self.on = False
        elif self.rng.random() < self.p / 4:
            self.on = True
        m = self.rng.random(o.shape) < 0.25
        return np.where(m & self.on, 1 - o, o)


class Sticky(Corruption):
    name = "sticky"

    def reset(self, rng):
        super().reset(rng)
        self.stuck = np.zeros((2, 5, 5), bool)

    def apply(self, o, env):
        u = self.rng.random((2, 2, 5, 5))
        self.stuck = np.where(self.stuck, u[0] >= 0.2, u[1] < self.p / 5)
        return np.where(self.stuck, 1 - o, o)


class Dropout(Corruption):
    name = "dropout"

    def apply(self, o, env):
        return np.zeros_like(o) if self.rng.random() < self.p else o


class FeatDrop(Corruption):
    name = "featdrop"

    def apply(self, o, env):
        m = self.rng.random(o.shape) < self.p
        return np.where(m, 0.0, o)


class Stale(Corruption):
    name = "stale"

    def reset(self, rng):
        super().reset(rng)
        self.prev = None

    def apply(self, o, env):
        out = self.prev if (self.prev is not None and self.rng.random() < self.p) else o
        self.prev = out
        return out


class Bias(Corruption):
    name = "bias"

    def apply(self, o, env):
        m = (self.rng.random(o[0].shape) < self.p) & (o[0] < 0.5)
        o = o.copy()
        o[0] = np.where(m, 1.0, o[0])
        return o


KINDS = {c.name: c for c in (Flip, Burst, Sticky, Dropout, FeatDrop, Stale, Bias)}
LEVELS = (0.0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30)


def make(kind: str | None, p: float):
    if kind is None or p <= 0:
        return None
    return KINDS[kind](p)
