"""Figures for results/. Static PNGs, light background."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pr_curves(y, scores: dict, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for (name, p), c in zip(scores.items(), SERIES):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=c, linewidth=2, label=name)
    ax.set_xlabel("Recall", color=TEXT)
    ax.set_ylabel("Precision", color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Test set precision-recall (seed 0)", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def per_pattern_bars(rows, labels: dict, path):
    patterns = [("ap_mule_ring", "Mule ring"), ("ap_card_testing", "Card testing"),
                ("ap_collusion", "Collusion")]
    models = [r["model"] for r in rows]
    x = np.arange(len(patterns))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for i, (r, c) in enumerate(zip(rows, SERIES)):
        vals = [r[k] for k, _ in patterns]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w - 0.02, color=c,
                      label=labels[r["model"]])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, [p[1] for p in patterns])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Average precision", color=TEXT)
    ax.set_title("AP by fraud pattern, mean of 3 seeds (each pattern vs all legit traffic)", color=TEXT,
                 fontsize=11, loc="left")
    _style(ax)
    ax.grid(False, axis="x")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=2, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def freshness(groups: dict, path):
    """groups: label -> list of rows with 'label' (refresh interval) and 'ap'."""
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=150)
    allv = []
    for (name, rows), c in zip(groups.items(), SERIES):
        xs = np.arange(len(rows))
        ap = [r["ap"] for r in rows]
        allv += ap
        ax.plot(xs, ap, color=c, linewidth=2, marker="o", markersize=7, label=name)
        for x, v in zip(xs, ap):
            ax.text(x, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(np.arange(len(rows)), [r["label"] for r in rows])
    ax.set_xlabel("How often account embeddings are recomputed while serving", color=TEXT)
    ax.set_ylabel("Test AP", color=TEXT)
    ax.set_ylim(min(allv) - 0.03, max(allv) + 0.03)
    ax.set_title("GraphSAGE stream replay: embedding freshness vs accuracy", color=TEXT,
                 fontsize=11, loc="left")
    _style(ax)
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
