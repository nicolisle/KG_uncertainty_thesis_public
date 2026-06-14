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
            "probability": e["mil_probability"],
            "label": "In OpenTargets" if e["in_opentargets"] else "Not in OpenTargets",
        }
        for e in entries
        if e.get("mil_probability") is not None and e.get("in_opentargets") is not None
    ])

    n_counts = df.groupby("label", sort=False)["probability"].count()
    palette  = {"In OpenTargets": "#2ecc71", "Not in OpenTargets": "#e74c3c"}
    order    = ["In OpenTargets", "Not in OpenTargets"]

    # --- Compute stats ---
    stats = {}
    for lbl in order:
        g = df[df["label"] == lbl]["probability"]
        ac = pd.Series([
            e["article_count"] for e in entries
            if (("In OpenTargets" if e["in_opentargets"] else "Not in OpenTargets") == lbl)
            and e.get("article_count") is not None
        ])
        stats[lbl] = {
            "n":       len(g),
            "mean":    g.mean(),
            "median":  g.median(),
            "max":     g.max(),
            "min":     g.min(),
            "std":     g.std(),
            "mean_ac": ac.mean() if len(ac) else float("nan"),
            "max_ac":  ac.max()  if len(ac) else float("nan"),
        }

    iot   = stats["In OpenTargets"]
    notot = stats["Not in OpenTargets"]
    delta_mean   = iot["mean"]   - notot["mean"]
    delta_median = iot["median"] - notot["median"]

    table_rows = [
        ("Metric",                  "In OT",                      "Not in OT"),
        ("Count (n)",               f'{iot["n"]:,}',              f'{notot["n"]:,}'),
        ("Mean probability",        f'{iot["mean"]:.4f}',         f'{notot["mean"]:.4f}'),
        ("Median probability",      f'{iot["median"]:.4f}',       f'{notot["median"]:.4f}'),
        ("Max probability",         f'{iot["max"]:.4f}',          f'{notot["max"]:.4f}'),
        ("Min probability",         f'{iot["min"]:.4f}',          f'{notot["min"]:.4f}'),
        ("Std probability",         f'{iot["std"]:.4f}',          f'{notot["std"]:.4f}'),
        ("Mean article count",      f'{iot["mean_ac"]:.2f}',      f'{notot["mean_ac"]:.2f}'),
        ("Max article count",       f'{iot["max_ac"]:.0f}',       f'{notot["max_ac"]:.0f}'),
        ("\u0394 mean (In − Not)",   f'{delta_mean:+.4f}',  ""),
        ("\u0394 median (In − Not)", f'{delta_median:+.4f}',""),
    ]

    fig, ax = plt.subplots(figsize=(5, 6))

    fig.suptitle("Logistic Regression (only article count)", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.96, "Predicted Probability by OpenTargets Label", ha="center", va="top", fontsize=10)

    sns.violinplot(
        data=df, x="label", y="probability",
        hue="label", order=order,
        inner=None,
        cut=0,
        palette=palette,
        saturation=0.75,
        linewidth=0.8,
        ax=ax,
    )

    sns.boxplot(
        data=df, x="label", y="probability",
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
        group = df[df["label"] == lbl]["probability"]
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
    ax.set_ylabel("Model Confidence", fontsize=10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks(np.arange(0.0, 1.01, 0.1))
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # --- Print stats to stdout ---
    print(f"\n  {'Metric':<30} {'In OT':>10}  {'Not in OT':>10}")
    print("  " + "-" * 54)
    for label, v_iot, v_notot in table_rows[1:]:
        print(f"  {label:<30} {v_iot:>10}  {v_notot:>10}")

    plt.tight_layout()
    out_path = f"{out_dir}/{stem}_mil_probability_combined.png"
    # fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    # print(f"  Plot saved to: {out_path}")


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