#!/usr/bin/env python3
"""Figure for research/cross_game.py: within-game vs cross-game AUC per decoder."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open("results/cross_game/cross_game.json"))
models = [("lr", "Logistic regression\n(deployed)"), ("mlp", "Neural network\n(MLP)"), ("hgb", "Boosted trees")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, t in zip(axes, ["valence", "arousal"]):
    x = np.arange(len(models)); w = 0.36
    wi = [r[t][m]["within_auc"] for m, _ in models]; cr = [r[t][m]["cross_auc"] for m, _ in models]
    ax.bar(x - w / 2, wi, w, color="#4c7fb3", label="Same games, new people")
    ax.bar(x + w / 2, cr, w, color="#d98c3f", label="Other games, new people")
    for i, (a, b) in enumerate(zip(wi, cr)):
        ax.text(i - w / 2, a + 0.008, f"{a:.2f}", ha="center", fontsize=8); ax.text(i + w / 2, b + 0.008, f"{b:.2f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="#555", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in models], fontsize=8); ax.set_title(t.capitalize(), fontsize=10)
    ax.set_ylim(0.4, 0.85); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("AUC (brain-only features)", fontsize=9)
axes[0].text(-0.62, 0.507, "chance", fontsize=7.5, color="#555")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.93))
fig.suptitle("GAMEEMO decoders recognise the game, not the emotion (28 people, leave-one-person-out)", fontsize=9.5, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig("results/cross_game/fig_cross_game.png", dpi=200); fig.savefig("results/cross_game/fig_cross_game.pdf")
