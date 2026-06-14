"""
Standalone plot script: single violin plot with embedded boxplot
for MIL predictions vs OpenTargets ground truth, using seaborn.

Usage:
    python plot_mil_combined.py --predictions path/to/preds.json
    python plot_mil_combined.py --predictions preds.json --title "My Model" --subtitle "subtitle"
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_predictions(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of prediction dicts, got {type(data)}")
    return data


def plot_combined(entries: list[dict], stem: str):
    out_dir = "results"
    Path(out_dir).mkdir(exist_ok=True)

    df = pd.DataFrame([
        {
            "article_count": e["article_count"],
            "label": "In OpenTargets" if e["in_opentargets"] else "Not in OpenTargets",
        }
        for e in entries
        if e.get("article_count") is not None and e.get("in_opentargets") is not None
    ])

    n_counts = df.groupby("label", sort=False)["article_count"].count()
    palette  = {"In OpenTargets": "#2ecc71", "Not in OpenTargets": "#e74c3c"}
    order    = ["In OpenTargets", "Not in OpenTargets"]

    fig, ax = plt.subplots(figsize=(5, 6))

    fig.suptitle("Article Count by OpenTargets Label", fontsize=12, fontweight="bold")

    sns.violinplot(
        data=df, x="label", y="article_count",
        hue="label", order=order,
        inner=None,
        cut=0,
        palette=palette,
        saturation=0.75,
        linewidth=0.8,
        ax=ax,
    )

    sns.boxplot(
        data=df, x="label", y="article_count",
        order=order,
        width=0.15,
        palette  = {"In OpenTargets": "#b8f7d2ed", "Not in OpenTargets": "#f1b1aaee"},
        linewidth=1.5,
        flierprops=dict(marker="o", markersize=3, alpha=0.5,
                        markeredgewidth=0.8),
        medianprops=dict(color="black", linewidth=2),
        boxprops=dict(edgecolor="black", alpha=0.75),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
        ax=ax,
    )

    # Mean markers
    for i, lbl in enumerate(order):
        group = df[df["label"] == lbl]["article_count"]
        ax.scatter(i, group.mean(), marker="X", s=80,
                   color="white", edgecolors="black", linewidths=1.2,
                   zorder=5)

    # Legend
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="X", color="w", markerfacecolor="white",
               markeredgecolor="black", markersize=8, label="Mean")
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="upper right")

    # Update x-tick labels to include n counts
    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        [f"{lbl}\n(n={n_counts.get(lbl, 0):,})" for lbl in order],
        fontsize=9,
    )

    ax.set_xlabel("")
    ax.set_ylabel("Article Count", fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = f"{out_dir}/{stem}_mil_probability_combined1.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True,
                        help="JSON file written by --save-predictions")
    parser.add_argument("--title", default="",
                        help="Main title for the figure (bold)")
    parser.add_argument("--subtitle", default="",
                        help="Subtitle shown below the main title")
    args = parser.parse_args()

    print(f"\nLoading predictions: {args.predictions}")
    entries = load_predictions(args.predictions)
    entries = [e for e in entries
               if e.get("mil_probability") is not None
               and e.get("in_opentargets") is not None]
    if not entries:
        print("No usable predictions (need both mil_probability and in_opentargets).")
        sys.exit(0)

    stem = Path(args.predictions).stem
    plot_combined(entries, stem)
    print()


if __name__ == "__main__":
    main()