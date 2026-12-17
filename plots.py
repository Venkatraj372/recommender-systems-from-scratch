"""Charts: accuracy vs coverage, and who each model works for."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLOTS = Path(__file__).parent / "plots"
COLORS = {"Random": "#d1d5db", "Popularity": "#9ca3af", "MF on star ratings": "#ea580c", "Item-kNN": "#60a5fa",
          "Implicit ALS": "#7c3aed", "EASE": "#2563eb"}


def accuracy_chart(r):
    m = r["models"]
    names = list(m)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    hr = [m[n]["hit_rate@10"] for n in names]
    bars = ax.bar(names, hr, color=[COLORS[n] for n in names])
    for b, n in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{m[n]['hit_rate@10']:.1%}", ha="center", fontsize=9)
    ax.set_ylabel("hit rate @10 (next movie is in the top 10)")
    ax.set_title(f"Predicting each user's next movie out of {r['data']['movies']:,}")
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    for n in names:
        ax.scatter(m[n]["coverage"], m[n]["hit_rate@10"], s=90, color=COLORS[n], zorder=3)
        ax.annotate(n, (m[n]["coverage"], m[n]["hit_rate@10"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("catalogue coverage (share of movies recommended to anyone)")
    ax.set_ylabel("hit rate @10")
    ax.set_title("Accurate AND diverse? (top-right is best)")
    ax.set_xlim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "accuracy_vs_coverage.png", dpi=150)
    plt.close(fig)


def breakdown_chart(r):
    m = r["models"]
    names = [n for n in m if n != "Random"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, key, title in ((axes[0], "hit_rate_by_target_popularity", "…by how popular the next movie is"),
                           (axes[1], "hit_rate_by_user_activity", "…by how many movies the user has rated")):
        groups = list(m[names[0]][key])
        if key == "hit_rate_by_target_popularity":
            groups = ["top 1% (blockbusters)", "top 1-10%", "long tail (other 90%)"]
        else:
            groups = ["light (<50 movies)", "medium (50-199)", "heavy (200+)"]
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar(np.arange(len(groups)) + i * w, [m[n][key].get(g, 0) for g in groups], w, color=COLORS[n], label=n)
        ax.set_xticks(np.arange(len(groups)) + w * (len(names) - 1) / 2)
        ax.set_xticklabels(groups, fontsize=9)
        ax.set_title("Hit rate @10 " + title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "who_it_works_for.png", dpi=150)
    plt.close(fig)


def make_plots(r):
    PLOTS.mkdir(exist_ok=True)
    accuracy_chart(r)
    breakdown_chart(r)
