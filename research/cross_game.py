#!/usr/bin/env python3
"""Cross-stimulus test: does a decoder read emotion, or recognise the game?

In GAMEEMO every person plays the same four games, and each game has one fixed label (a 2x2 design:
game 0 = unpleasant/calm, 1 = pleasant/calm, 2 = unpleasant/aroused, 3 = pleasant/aroused). A decoder can therefore
score well out-of-person by recognising *which game* is on screen (its visuals, sounds, pace and the eye and head
movements they cause) without reading emotion at all. Flexible models are the most able to do that.

The test: train a valence decoder on the two calm games only (0 vs 1) and test it on the two aroused games (2 vs 3),
in people it has never seen, then swap; for arousal, train on the unpleasant games (0 vs 2) and test on the pleasant
ones (1 vs 3), and swap. Different games carry the same label contrast, so a decoder of emotion should transfer and a
recogniser of games should fall to chance (0.5).

Reported per model: within-game and cross-game LOSO balanced accuracy and AUC (AUC ignores a constant offset
between games, which would otherwise push every window of the other games to one class). Features are the deployed brain-only features (brain_live), as in research/model_search.py.

  python research/cross_game.py --out results/cross_game
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emotif import audit  # noqa: E402
from brain_decoder import std  # noqa: E402
from model_search import CACHE, brain_features, make  # noqa: E402

SPLITS = {   # target: [(train games, test games), ...]
    "valence": [((0, 1), (2, 3)), ((2, 3), (0, 1))],
    "arousal": [((0, 2), (1, 3)), ((1, 3), (0, 2))],
}


MARGIN = 0.05   # equivalence margin around chance AUC (0.45 to 0.55), set before looking at the results


def person_stats(per_subject, n_boot=10000, seed=0):
    """Per-person AUC (mean of the two split directions), a bootstrap 95 % CI over people, a t-test against 0.5 and
    a TOST equivalence test that the mean lies within 0.5 +- MARGIN (a null result needs this to be called 'at chance')."""
    from scipy import stats
    v = np.array([np.mean(a) for a in per_subject.values()])
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    t_lo = stats.ttest_1samp(v, 0.5 - MARGIN, alternative="greater").pvalue
    t_hi = stats.ttest_1samp(v, 0.5 + MARGIN, alternative="less").pvalue
    return {"n": int(len(v)), "mean": float(v.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_vs_chance": float(stats.ttest_1samp(v, 0.5).pvalue), "p_tost": float(max(t_lo, t_hi)), "margin": MARGIN}


def game_of(groups):
    return np.array([int(g.split("/")[1]) % 4 for g in groups])


def run(d, y, model, train_games, test_games, per_subject=None):
    game = game_of(d["group"])
    pred, truth, score = [], [], []
    for s in np.unique(d["subject"]):
        tr = (d["subject"] != s) & np.isin(game, train_games) & ~np.isnan(y)
        te = (d["subject"] == s) & np.isin(game, test_games) & ~np.isnan(y)
        if not te.any():
            continue
        Xtr, Xte = brain_features(d, tr, te)
        Xtr, Xte = std(Xtr, Xte)
        clf = make(model).fit(Xtr, y[tr])
        pred.append(clf.predict(Xte)); truth.append(y[te])
        score.append(clf.predict_proba(Xte)[:, list(clf.classes_).index(1.0)])
        if per_subject is not None and len(np.unique(y[te])) == 2:
            from sklearn.metrics import roc_auc_score
            per_subject.setdefault(str(s), []).append(float(roc_auc_score(y[te], score[-1])))
    p, t, sc = np.concatenate(pred), np.concatenate(truth), np.concatenate(score)
    from sklearn.metrics import roc_auc_score
    # balanced accuracy needs the decision threshold to carry over; AUC asks only whether the decoder ranks the
    # pleasant (or aroused) windows above the others, so an offset between games can't hide real information
    return audit.balanced_accuracy(t, p, np.unique(t)), float(roc_auc_score(t, sc))


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/cross_game")
    ap.add_argument("--models", default="lr,mlp,hgb")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d = dict(np.load(CACHE, allow_pickle=False))
    res = {}
    for t, splits in SPLITS.items():
        y = d["y_" + t]
        res[t] = {}
        for m in a.models.split(","):
            ps_w, ps_c = {}, {}
            w = np.array([run(d, y, m, tr, tr, ps_w) for tr, _ in splits]).mean(0)     # same games, new people
            c = np.array([run(d, y, m, tr, te, ps_c) for tr, te in splits]).mean(0)    # other games, new people
            res[t][m] = {"within_bacc": float(w[0]), "within_auc": float(w[1]), "cross_bacc": float(c[0]), "cross_auc": float(c[1]),
                         "within_people": person_stats(ps_w), "cross_people": person_stats(ps_c)}
            cp = res[t][m]["cross_people"]
            print(f"{t:8s} {m:4s} within-game bacc {w[0]:.3f} AUC {w[1]:.3f} | cross-game bacc {c[0]:.3f} AUC {c[1]:.3f} "
                  f"| per-person cross AUC {cp['mean']:.3f} [{cp['ci95'][0]:.3f}, {cp['ci95'][1]:.3f}], equivalent to chance (±{MARGIN}): p = {cp['p_tost']:.4f}", flush=True)
    with open(os.path.join(a.out, "cross_game.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
