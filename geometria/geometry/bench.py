"""Micro-benchmark: CPU latency of causal mixers at one sequence length (forward only, batch 8).

This measures operator cost only. It says nothing about model quality; a matched-quality comparison is Milestone 2.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from .mixer import CausalGrassmannMixer, mixer_flops_per_token, mixer_param_count


class CausalSelfAttention(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        return self.att(x, x, x, attn_mask=mask, need_weights=False)[0]


def _time(m, x, reps=20):
    with torch.no_grad():
        for _ in range(3):
            m(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            m(x)
    return (time.perf_counter() - t0) / reps


def run(seq=256, d=64, batch=8, threads=None):
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(0)
    x = torch.randn(batch, seq, d)
    offs = (1, 2, 4, 8)
    cands = {
        "grassmann_full_r8": CausalGrassmannMixer(d, 8, offs, "full"),
        "grassmann_full_r16": CausalGrassmannMixer(d, 16, offs, "full"),
        "grassmann_factorised_r16_k16": CausalGrassmannMixer(d, 16, offs, "factorised", 16),
        "grassmann_factorised_r32_k32": CausalGrassmannMixer(d, 32, offs, "factorised", 32),
        "causal_attention_4h": CausalSelfAttention(d),
    }
    out = {"seq": seq, "d": d, "batch": batch, "threads": torch.get_num_threads(), "rows": {}}
    for k, m in cands.items():
        row = {"params": mixer_param_count(m), "ms_per_forward": round(1000 * _time(m, x), 3)}
        if isinstance(m, CausalGrassmannMixer):
            row["macs_per_token_est"] = mixer_flops_per_token(d, m.r, len(offs), m.mode, m.n_feat)["total"]
        else:
            row["macs_per_token_est"] = 4 * d * d + 2 * seq * d / 2  # projections + average causal score/value work
        out["rows"][k] = row
    return out
