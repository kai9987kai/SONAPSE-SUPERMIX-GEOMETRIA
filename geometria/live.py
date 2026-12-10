"""Live terminal mode: watch an exported GMTR model act on real split layouts, with its action probabilities and a
hidden-state sparkline at every step. The episodes are the real evaluation layouts (dev / validation seeds), driven
by the Python reference runtime, so what you see is exactly what the evaluation measures for those seeds."""
from __future__ import annotations

import sys
import time

import numpy as np

ARROWS = "^v<>"
SPARK = " .:-=+*#%@"


def render(env, ag, a, ep, k, n_ep):
    s = env.size
    rows = []
    for y in range(s):
        line = ""
        for x in range(s):
            if (y, x) == env.pos:
                line += "A"
            elif env.walls[y, x]:
                line += "#"
            elif (y, x) in env.res:
                line += "o"
            elif abs(y - env.pos[0]) <= 2 and abs(x - env.pos[1]) <= 2:
                line += ","
            else:
                line += "."
        rows.append(line)
    lg = ag.logits[0]
    p = np.exp(lg - lg.max()); p /= p.sum()
    probs = "  ".join(f"{ARROWS[i]} {p[i]:.2f}" for i in range(4))
    h = np.asarray(ag.h[0] if hasattr(ag, "h") else [], float).ravel()[:64]
    spark = "".join(SPARK[min(9, int(abs(v) * 9.99))] for v in h)
    side = [f"episode {k + 1}/{n_ep}  seed {env.seed}", f"step {env.t}/{env.max_steps}  action {ARROWS[a] if a is not None else '-'}",
            f"collected {len(env.res0) - len(env.res)}/{len(env.res0)}", f"p(action): {probs}", f"|h| (first 64): {spark}"]
    return "\n".join(r + "   " + (side[i] if i < len(side) else "") for i, r in enumerate(rows))


def live(model_path, split="dev", start=0, episodes=3, delay=0.08, plain=False, out=sys.stdout):
    from .baselines import rollout
    from .baselines.ascent_vendor.env import GridWorld
    from .formats import gmtr
    from .policy.gru_numpy import FactorGRUAgent
    _, L = gmtr.load(model_path)
    seeds = rollout.seeds(split)[start:start + episodes]
    wins = 0
    for k, s in enumerate(seeds):
        env = GridWorld(int(s))
        ag = FactorGRUAgent(L)
        ag.reset(1)
        a = None
        while not env.done:
            a = int(ag.step(env.obs()[None])[0])
            env.step(a)
            frame = render(env, ag, a, None, k, len(seeds))
            out.write(("" if plain else "\x1b[2J\x1b[H") + frame + "\n")
            out.flush()
            if delay:
                time.sleep(delay)
        wins += env.success
        out.write(f"-> {'SUCCESS' if env.success else 'fail'} in {env.t} steps\n\n")
    out.write(f"{wins}/{len(seeds)} episodes collected all resources ({split} seeds {start}..{start + len(seeds) - 1}).\n")
    return 0
