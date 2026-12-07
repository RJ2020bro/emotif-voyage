#!/usr/bin/env python3
"""Permutation test for the cross-game result (research/cross_game.py): is the deployed decoder's cross-game AUC
distinguishable from a decoder trained on shuffled labels?

Each permutation shuffles the labels among each person's own windows (so every person keeps their class balance
but the link between brain data and label is gone), then reruns the exact cross-game evaluation: train on one pair of
games in 27 people, test on the other pair in the 28th, both directions. The observed AUC is compared with that null
distribution, two-sided (distance from 0.5). Logistic regression only (the deployed decoder); the other models cost
far more per fit and gave the same picture in cross_game.py.

  python research/cross_game_perm.py --perms 200 --out results/cross_game
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_game import SPLITS, run  # noqa: E402
from model_search import CACHE  # noqa: E402


def shuffled(y, subject, rng):
    out = y.copy()
    for s in np.unique(subject):
        idx = np.where((subject == s) & ~np.isnan(y))[0]
        out[idx] = y[rng.permutation(idx)]
    return out


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/cross_game")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d = dict(np.load(CACHE, allow_pickle=False))
    rng = np.random.default_rng(a.seed)
    res = {"model": "lr", "perms": a.perms, "seed": a.seed}
    for t, splits in SPLITS.items():
        y = d["y_" + t]
        obs = float(np.mean([run(d, y, "lr", tr, te)[1] for tr, te in splits]))
        null = []
        for k in range(a.perms):
            ys = shuffled(y, d["subject"], rng)
            null.append(float(np.mean([run(d, ys, "lr", tr, te)[1] for tr, te in splits])))
            if (k + 1) % 20 == 0:
                print(f"{t}: {k + 1}/{a.perms}", flush=True)
        null = np.array(null)
        p = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5))) / (a.perms + 1)
        res[t] = {"cross_auc": obs, "null_mean": float(null.mean()), "null_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
                  "p_two_sided": float(p), "null": [round(x, 5) for x in null.tolist()]}
        print(f"{t}: cross-game AUC {obs:.3f}; shuffled-label null {null.mean():.3f} [{res[t]['null_95'][0]:.3f}, {res[t]['null_95'][1]:.3f}]; p = {p:.3f}", flush=True)
    with open(os.path.join(a.out, "cross_game_perm.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
