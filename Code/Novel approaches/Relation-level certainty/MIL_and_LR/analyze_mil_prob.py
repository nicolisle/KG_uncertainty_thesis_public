#!/usr/bin/env python3
"""
Compares mil_probability for in_opentargets=True vs False,
grouped by article_count, and saves a plot.

Usage:
    python analyze_mil_probability.py <path_to_json_file>
"""

import json
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def analyze(filepath: str) -> None:
    with open(filepath) as f:
        data = json.load(f)

    # Group mil_probability values by (article_count, in_opentargets)
    groups: dict[tuple, list[float]] = defaultdict(list)

    for entry in data:
        article_count = entry.get("article_count")
        in_ot = entry.get("in_opentargets")
        prob = entry.get("mil_probability")

        if article_count is None or in_ot is None or prob is None:
            continue

        groups[(article_count, in_ot)].append(prob)

    all_counts = sorted({k[0] for k in groups})
    article_counts = [ac for ac in all_counts
                      if groups.get((ac, True)) and groups.get((ac, False))]

    true_means, false_means, true_sems, false_sems, diffs = [], [], [], [], []
    for ac in article_counts:
        tv = groups.get((ac, True),  [])
        fv = groups.get((ac, False), [])
        tm = np.mean(tv)  if tv else None
        fm = np.mean(fv) if fv else None
        true_means.append(tm)
        false_means.append(fm)
        true_sems.append(np.std(tv, ddof=1) / np.sqrt(len(tv)) if len(tv) > 1 else 0.0)
        false_sems.append(np.std(fv, ddof=1) / np.sqrt(len(fv)) if len(fv) > 1 else 0.0)
        diffs.append(tm - fm if tm is not None and fm is not None else None)

    # ── Print table ──────────────────────────────────────────────────────────
    header = (f"{'Article count':>14}  {'Mean (OT=True)':>14}  {'N (OT=True)':>11}  "
              f"{'Mean (OT=False)':>15}  {'N (OT=False)':>12}  {'Difference (T-F)':>16}")
    print(header)
    print("-" * len(header))
    for i, ac in enumerate(article_counts):
        tv = groups.get((ac, True),  [])
        fv = groups.get((ac, False), [])
        tm_s = f"{true_means[i]:.6f}"  if true_means[i]  is not None else "N/A"
        fm_s = f"{false_means[i]:.6f}" if false_means[i] is not None else "N/A"
        d_s  = f"{diffs[i]:+.6f}"      if diffs[i]       is not None else "N/A"
        print(f"{ac:>14}  {tm_s:>14}  {len(tv):>11}  {fm_s:>15}  {len(fv):>12}  {d_s:>16}")

    # ── Weighted average differences by bag-size range ───────────────────────
    def weighted_avg_diff(lo, hi):
        in_range = [(ac, i) for i, ac in enumerate(article_counts)
                    if lo <= ac <= hi
                    and groups.get((ac, True)) and groups.get((ac, False))] #Also handles if one of two groups is empty
        if not in_range: 
            return None
        total_n = sum(
            len(groups[(ac, True)]) + len(groups[(ac, False)])
            for ac, _ in in_range
        )
        if total_n == 0:
            return None
        return sum(
            ((len(groups[(ac, True)]) + len(groups[(ac, False)])) / total_n) * diffs[i]
            for ac, i in in_range
            if diffs[i] is not None
        )

    def harmonic_weighted_avg_diff(lo, hi):
        in_range = [(ac, i) for i, ac in enumerate(article_counts)
                    if lo <= ac <= hi
                    and groups.get((ac, True)) and groups.get((ac, False))]
        if not in_range:
            return None
        weights = {}
        for ac, i in in_range:
            n_t = len(groups[(ac, True)])
            n_f = len(groups[(ac, False)])
            weights[(ac, i)] = (2 * n_t * n_f) / (n_t + n_f) if (n_t + n_f) > 0 else 0.0
        total_w = sum(weights.values())
        if total_w == 0:
            return None
        return sum(
            (weights[(ac, i)] / total_w) * diffs[i]
            for ac, i in in_range
            if diffs[i] is not None
        )

    print()
    print(f"{'Range':>6}  {'Total-N weighted':>18}  {'Harmonic-mean weighted':>22}")
    print("-" * 52)
    for label, lo, hi in [("1–5",   1,  5),
                           ("10–30", 10, 30),
                           ("1–30",  1,  30)]:
        avg_total    = weighted_avg_diff(lo, hi)
        avg_harmonic = harmonic_weighted_avg_diff(lo, hi)
        t_str = f"{avg_total:+.6f}"    if avg_total    is not None else "N/A"
        h_str = f"{avg_harmonic:+.6f}" if avg_harmonic is not None else "N/A"
        print(f"{label:>6}  {t_str:>18}  {h_str:>22}")

    # ── Plot ─────────────────────────────────────────────────────────────────
    x = np.arange(len(article_counts))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [2, 1]})
    fig.subplots_adjust(hspace=0.45)

    BLUE   = "#378ADD"
    ORANGE = "#D85A30"

    # Top panel: means ± SEM
    ax = axes[0]
    w = 0.35
    ax.bar(x - w/2, [v if v is not None else 0 for v in true_means],  w,
           yerr=[s if true_means[i]  is not None else 0 for i, s in enumerate(true_sems)],
           label="OT = True",  color=BLUE,   alpha=0.85, capsize=4, error_kw={"linewidth": 1})
    ax.bar(x + w/2, [v if v is not None else 0 for v in false_means], w,
           yerr=[s if false_means[i] is not None else 0 for i, s in enumerate(false_sems)],
           label="OT = False", color=ORANGE, alpha=0.85, capsize=4, error_kw={"linewidth": 1})

    # Overlay individual points with jitter
    rng = np.random.default_rng(0)
    for i, ac in enumerate(article_counts):
        for vals, offset, color in [
            (groups[(ac, True)],  -w/2, BLUE),
            (groups[(ac, False)],  w/2, ORANGE),
        ]:
            if vals:
                jitter = rng.uniform(-0.08, 0.08, len(vals))
                ax.scatter(np.full(len(vals), i + offset) + jitter, vals,
                           s=18, color=color, alpha=0.4, linewidths=0, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(article_counts)
    ax.set_xlabel("Article count", labelpad=6)
    ax.set_ylabel("mil_probability")
    ax.set_title("Mean mil_probability by article count (±SEM, with individual points)")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # Bottom panel: difference (OT True − False)
    ax2 = axes[1]
    diff_vals   = [d if d is not None else 0 for d in diffs]
    diff_colors = [BLUE if d >= 0 else ORANGE for d in diff_vals]
    ax2.bar(x, diff_vals, color=diff_colors, alpha=0.85)
    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(article_counts)
    ax2.set_xlabel("Article count", labelpad=6)
    ax2.set_ylabel("Δ mil_probability\n(True − False)")
    ax2.set_title("Difference in mean mil_probability (OT True − False)")
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%+.2f"))
    ax2.spines[["top", "right"]].set_visible(False)

    # Sample-size annotations on difference bars
    for i, ac in enumerate(article_counts):
        n_t = len(groups.get((ac, True),  []))
        n_f = len(groups.get((ac, False), []))
        ax2.text(i, ax2.get_ylim()[0] - 0.01 * (ax2.get_ylim()[1] - ax2.get_ylim()[0]),
                 f"n={n_t}/{n_f}", ha="center", va="top", fontsize=7,
                 color="grey", transform=ax2.transData)

    out_path = "mil_probability_plot.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {out_path}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <path_to_json_file>")
        sys.exit(1)

    analyze(sys.argv[1])