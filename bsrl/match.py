"""Fast policy-only matches between networks and scripted snakes (no search)."""

import time

import numpy as np

import bscore

SCRIPTED = {"cautious": 100, "greedy": 101, "aggressive": 102}


def play(net, opp, lineup, n_games, n_slots=64, seed=None, policy_only=True, sims=16):
    """Seat code 0 = `net`, 1 = `opp`, 100-102 = scripted. Returns per-game candidate stats."""
    seed = int(time.time() * 1000) & 0xFFFFFFFF if seed is None else seed
    pool = bscore.Pool(
        n_slots, seed, has_old=opp is not None, lineup=list(lineup), policy_only=policy_only, noise=False,
        record=False, p_full=1.0, sims_full=sims, scripted_temp=5.0,
    )
    out = []
    while len(out) < n_games:
        planes, glob, nets = pool.prepare()
        m = len(nets)
        k = int((nets == 0).sum())  # current-net views come first
        l1, v1 = net(planes[:k], glob[:k])
        if k < m:
            l2, v2 = opp(planes[k:], glob[k:])
            l1, v1 = np.concatenate([l1, l2]), np.concatenate([v1, v2])
        logits, values = l1, v1
        pool.apply(logits, values)
        for seats, scores, turns in pool.results():
            me = seats.index(0)
            out.append(dict(score=scores[me], first=float(scores[me] >= max(scores) - 1e-6 and scores[me] > 0), turns=turns))
    out = out[:n_games]
    sc = np.array([o["score"] for o in out])
    return dict(
        games=len(out),
        mean_score=float(sc.mean()),
        se=float(sc.std() / np.sqrt(len(sc))),
        first_rate=float(np.mean([o["first"] for o in out])),
        mean_turns=float(np.mean([o["turns"] for o in out])),
    )
