"""
Evaluation script for iKraph drug-disease relations vs OpenTargets ground truth.
"""

import json
import re
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


# ----------------------------------------------
# OpenTargets ground-truth totals (from OneNote)
# ----------------------------------------------

APPROVED_PAIRS = {
    "4":     9_336,
    "4_3":   23_679,
    "4_3_2": 44_831,
}


def infer_total_positives(filename: str) -> tuple[int | None, str | None]:
    """
    Parse the MAXPHASE tag from the filename and return
    (total_approved_pairs, phase_label).
    Returns (None, None) if no match is found.
    """
    match = re.search(r"MAXPHASE\(([^)]+)\)", filename)
    if not match:
        return None, None
    phase_key = match.group(1)          # e.g. "4_3_2"
    total = APPROVED_PAIRS.get(phase_key)
    label = f"Phase {phase_key.replace('_', '/')}"
    return total, label


# ----------------------------------------------
# Helpers
# ----------------------------------------------

def load_data(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def filter_mapped(data: list[dict]) -> list[dict]:
    """Keep only entries where mapping_success is True."""
    return [e for e in data if e.get("mapping_success") is True]


def safe_mean(values):
    return float(np.mean(values)) if values else float("nan")


def safe_max(values):
    return float(np.max(values)) if values else float("nan")


def safe_median(values):
    return float(np.median(values)) if values else float("nan")


def safe_psr(values):
    """
    PSR (Probabilistic Source Reliability) aggregation:
        P = 1 - prod(1 - p_i)
    Interprets the relation probability as the probability that at least
    one of the N supporting articles is correct.
    """
    if not values:
        return float("nan")
    return float(1.0 - np.prod([1.0 - p for p in values]))


def section(title: str):
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def row(label: str, value, fmt=".4f"):
    if isinstance(value, float) and not np.isnan(value):
        print(f"  {label:<42} {value:{fmt}}")
    else:
        print(f"  {label:<42} {value}")


# ----------------------------------------------
# Metrics
# ----------------------------------------------

def precision_recall_f1(entries: list[dict], total_positives=None) -> dict:
    """
    Treat in_opentargets == True as the positive class (ground truth).
    iKraph predicts a relation exists for every mapped entry (all are 'predicted positive').

        TP  = mapped & in_opentargets == True
        FP  = mapped & in_opentargets == False
        FN  = total_positives - TP   (OpenTargets pairs iKraph did NOT surface)

    Precision = TP / (TP + FP)
    Recall    = TP / (TP + FN)  -- proper recall when total_positives is known
    F1        = harmonic mean of precision and recall
    """
    tp = sum(1 for e in entries if e.get("in_opentargets") is True)
    fp = sum(1 for e in entries if e.get("in_opentargets") is False)
    total_mapped = tp + fp

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    fn = max(total_positives - tp, 0)

    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else float("nan")
    )

    return {
        "total_mapped":    total_mapped,
        "total_positives": total_positives,
        "tp":              tp,
        "fp":              fp,
        "fn":              fn,
        "precision":       precision,
        "recall":          recall,
        "f1":              f1,
    }


def score_stats(entries: list[dict]) -> dict:
    """Compute avg/max/psr score, probability, and article_count split by in_opentargets.

    PSR (Probabilistic Source Reliability):
        P = 1 - prod_i(1 - p_i)
    Per-article probabilities are read from the 'probabilities' list field when
    present.  If that field is absent the PSR value is NaN.
    """
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def extract(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    def psr_values(subset):
        """Compute per-relation PSR probabilities from the per-article probability fields."""
        result = []
        for e in subset:
            articles = e.get("articles")
            if articles and isinstance(articles, list):
                probs = [a["probability"] for a in articles if a.get("probability") is not None]
                if probs:
                    result.append(safe_psr(probs))
        return result

    return {
        "in_ot": {
            "avg_probability":        safe_mean(extract(pos, "avg_probability")),
            "max_probability":        safe_mean(extract(pos, "max_probability")),
            "psr_probability":        safe_mean(psr_values(pos)),
            "median_avg_probability": safe_median(extract(pos, "avg_probability")),
            "median_psr_probability": safe_median(psr_values(pos)),
            "max_prob_max":           safe_max(extract(pos, "max_probability")),
            "max_psr_prob":           safe_max(psr_values(pos)),
            "mean_article_count":     safe_mean(extract(pos, "article_count")),
            "median_article_count":   safe_median(extract(pos, "article_count")),
            "max_article_count":      safe_max(extract(pos, "article_count")),
            "n":                      len(pos),
        },
        "not_in_ot": {
            "avg_probability":        safe_mean(extract(neg, "avg_probability")),
            "max_probability":        safe_mean(extract(neg, "max_probability")),
            "psr_probability":        safe_mean(psr_values(neg)),
            "median_avg_probability": safe_median(extract(neg, "avg_probability")),
            "median_psr_probability": safe_median(psr_values(neg)),
            "max_prob_max":           safe_max(extract(neg, "max_probability")),
            "max_psr_prob":           safe_max(psr_values(neg)),
            "mean_article_count":     safe_mean(extract(neg, "article_count")),
            "median_article_count":   safe_median(extract(neg, "article_count")),
            "max_article_count":      safe_max(extract(neg, "article_count")),
            "n":                      len(neg),
        },
    }


def loss_measures(entries: list[dict]) -> dict:
    """
    Binary cross-entropy and Brier score using avg_probability as the
    predicted probability and in_opentargets as the 0/1 label.

    Binary cross-entropy (log loss):
        L = -[y * log(p) + (1-y) * log(1-p)]

    Brier score:
        B = mean( (p - y)^2 )

    Mean Absolute Error (MAE):
        MAE = mean( |p - y| )
    """
    labels, probs = [], []
    for e in entries:
        label = e.get("in_opentargets")
        prob  = e.get("avg_probability")
        if label is None or prob is None:
            continue
        labels.append(int(label))
        probs.append(float(prob))

    if not labels:
        return {"n": 0, "log_loss": float("nan"), "brier": float("nan"), "mae": float("nan")}

    y = np.array(labels, dtype=float)
    p = np.array(probs,  dtype=float)

    # Clip probabilities to avoid log(0)
    eps = 1e-7
    p_clip = np.clip(p, eps, 1 - eps)

    log_loss = -np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip))
    brier    = np.mean((p - y) ** 2)
    mae      = np.mean(np.abs(p - y))

    # AUC-ROC (manual, no sklearn required)
    pos_probs = p[y == 1]
    neg_probs = p[y == 0]
    if len(pos_probs) > 0 and len(neg_probs) > 0:
        concordant = sum(
            1 for pp in pos_probs for np_ in neg_probs if pp > np_
        )
        tied       = sum(
            0.5 for pp in pos_probs for np_ in neg_probs if pp == np_
        )
        auc = (concordant + tied) / (len(pos_probs) * len(neg_probs))
    else:
        auc = float("nan")

    return {
        "n":        len(labels),
        "log_loss": float(log_loss),
        "brier":    float(brier),
        "mae":      float(mae),
        "auc_roc":  float(auc),
    }


# ----------------------------------------------
# Plots (seaborn combined violin + boxplot)
# ----------------------------------------------

def plot_probabilities(entries: list[dict], stem: str):
    """
    Produce separate combined violin + boxplot figures for:
        (1) Average Probability   -> <stem>_avg_probability_combined.png
        (2) PSR Probability       -> <stem>_psr_probability_combined.png
    """
    from matplotlib.lines import Line2D

    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def vals(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    def psr_vals(subset):
        result = []
        for e in subset:
            articles = e.get("articles")
            if articles and isinstance(articles, list):
                probs = [a["probability"] for a in articles
                         if a.get("probability") is not None]
                if probs:
                    result.append(safe_psr(probs))
        return result

    panels = [
        (
            "iKraph Probability Distribution: Average Aggregation",
            "Mean article probability per relation, by OpenTargets label",
            "avg_probability",
            {
                "In OpenTargets":     vals(pos, "avg_probability"),
                "Not in OpenTargets": vals(neg, "avg_probability"),
            },
        ),
        (
            "iKraph Probability Distribution: PSR Aggregation",
            "PSR-aggregated article probability per relation, by OpenTargets label",
            "psr_probability",
            {
                "In OpenTargets":     psr_vals(pos),
                "Not in OpenTargets": psr_vals(neg),
            },
        ),
    ]

    order       = ["In OpenTargets", "Not in OpenTargets"]
    palette     = {"In OpenTargets": "#2ecc71", "Not in OpenTargets": "#e74c3c"}
    box_palette = {"In OpenTargets": "#b8f7d2ed", "Not in OpenTargets": "#f1b1aaee"}

    for suptitle_text, subtitle, file_tag, group in panels:
        fig, ax = plt.subplots(figsize=(5, 6))

        rows = []
        for lbl in order:
            for v in group[lbl]:
                rows.append({"probability": v, "label": lbl})
        df = pd.DataFrame(rows)
        n_counts = {lbl: len(group[lbl]) for lbl in order}

        sns.violinplot(
            data=df, x="label", y="probability",
            hue="label", order=order,
            inner=None, cut=0,
            palette=palette, saturation=0.75, linewidth=0.8,
            ax=ax,
        )
        sns.boxplot(
            data=df, x="label", y="probability",
            order=order, width=0.15,
            palette=box_palette, linewidth=1.5,
            flierprops=dict(marker="o", markersize=3, alpha=0.5,
                            markeredgewidth=0.8),
            medianprops=dict(color="black", linewidth=2),
            boxprops=dict(edgecolor="black", alpha=0.75),
            whiskerprops=dict(color="black"),
            capprops=dict(color="black"),
            ax=ax,
        )

        for i, lbl in enumerate(order):
            g = df[df["label"] == lbl]["probability"]
            if len(g):
                ax.scatter(i, g.mean(), marker="X", s=80,
                           color="white", edgecolors="black",
                           linewidths=1.2, zorder=5)

        ax.legend(
            handles=[Line2D([0], [0], marker="X", color="w",
                            markerfacecolor="white", markeredgecolor="black",
                            markersize=8, label="Mean")],
            fontsize=9, loc="upper right",
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(
            [f"{lbl}\n(n={n_counts[lbl]:,})" for lbl in order],
            fontsize=9,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Probability", fontsize=10)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks(np.arange(0.0, 1.01, 0.1))
        ax.set_title(subtitle, fontsize=9.5)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        plt.tight_layout()
        # Position suptitle centered on the axes, not the figure
        ax_pos = ax.get_position()
        ax_center_x = (ax_pos.x0 + ax_pos.x1) / 2
        fig.suptitle(
            suptitle_text, fontsize=12, fontweight="bold",
            x=ax_center_x, y=0.98, ha="center",
        )
        fig.subplots_adjust(top=0.90)

        out_path = f"results/{stem}_{file_tag}_combined.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Plot saved to:    {out_path}")


def plot_article_counts(entries: list[dict], stem: str):
    """
    Single combined violin + boxplot for article_count,
    split by in_opentargets.
    """
    from matplotlib.lines import Line2D

    order   = ["In OpenTargets", "Not in OpenTargets"]
    palette = {"In OpenTargets": "#2ecc71", "Not in OpenTargets": "#e74c3c"}
    box_palette = {"In OpenTargets": "#b8f7d2ed", "Not in OpenTargets": "#f1b1aaee"}

    rows = []
    for e in entries:
        ac = e.get("article_count")
        ot = e.get("in_opentargets")
        if ac is not None and ot is not None:
            lbl = "In OpenTargets" if ot else "Not in OpenTargets"
            rows.append({"article_count": ac, "label": lbl})
    df = pd.DataFrame(rows)
    n_counts = df.groupby("label", sort=False)["article_count"].count()

    fig, ax = plt.subplots(figsize=(5, 6))

    sns.violinplot(
        data=df, x="label", y="article_count",
        hue="label", order=order,
        inner=None, cut=0,
        palette=palette, saturation=0.75, linewidth=0.8,
        ax=ax,
    )
    sns.boxplot(
        data=df, x="label", y="article_count",
        order=order, width=0.15,
        palette=box_palette, linewidth=1.5,
        flierprops=dict(marker="o", markersize=3, alpha=0.5,
                        markeredgewidth=0.8),
        medianprops=dict(color="black", linewidth=2),
        boxprops=dict(edgecolor="black", alpha=0.75),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black"),
        ax=ax,
    )

    for i, lbl in enumerate(order):
        g = df[df["label"] == lbl]["article_count"]
        if len(g):
            ax.scatter(i, g.mean(), marker="X", s=80,
                       color="white", edgecolors="black",
                       linewidths=1.2, zorder=5)

    ax.legend(
        handles=[Line2D([0], [0], marker="X", color="w",
                        markerfacecolor="white", markeredgecolor="black",
                        markersize=8, label="Mean")],
        fontsize=9, loc="upper right",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        [f"{lbl}\n(n={n_counts.get(lbl, 0):,})" for lbl in order],
        fontsize=9,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Article Count", fontsize=10)
    ax.set_ylim(0, 2000)
    ax.set_title("Article Count (article_count)", fontsize=11, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    ax_pos = ax.get_position()
    ax_center_x = (ax_pos.x0 + ax_pos.x1) / 2
    fig.suptitle(
        f"iKraph Article Count Distribution: In OpenTargets vs Not\n({stem})",
        fontsize=13, fontweight="bold",
        x=ax_center_x, y=0.98, ha="center",
    )
    fig.subplots_adjust(top=0.88)

    out_path = f"results/{stem}_article_counts_combined.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved to:    {out_path}")


# ----------------------------------------------
# Main
# ----------------------------------------------

def main():
    path = r"C:\Users\Nicol\OneDrive\Datalogi\10. Semester\Code\KG_uncertainty_thesis\Test framework\FINAL_relation_matchings_found\iKraph-OpenTargets\ikraph_drug_disease_opentargets_single_sentence_finalprob.json"
    print(f"\nLoading: {path}")
    data = load_data(path)
    print(f"Total entries in file:  {len(data):,}")

    mapped = filter_mapped(data)
    print(f"Entries with mapping_success=True: {len(mapped):,}")

    if not mapped:
        print("No mapped entries found. Exiting.")
        sys.exit(0)

    # Infer approved OT pair count from filename
    filename = Path(path).name
    total_positives, phase_label = (44831, "4_3_2")
    if total_positives is not None:
        print(f"Inferred phase: {phase_label}  ->  {total_positives:,} approved OT pairs (ground truth)")
    else:
        print("Warning: could not infer MAXPHASE from filename; recall will be approximate (FN=0).")

    # -- 1. Precision / Recall / F1 ----------------------
    section("1. Precision - Recall - F1")
    prf = precision_recall_f1(mapped, total_positives)
    adjusted_recall = prf["recall"]/(prf["total_mapped"]/len(data))
    row("Total entries in file",                 len(data),            fmt="d")
    row("Total mapped entries",               prf["total_mapped"],    fmt="d")
    if prf["total_positives"] is not None:
        row("Total OT positives (ground truth)",  prf["total_positives"], fmt="d")
    row("True Positives  (in OT = True)",     prf["tp"],              fmt="d")
    row("False Positives (in OT = False)",    prf["fp"],              fmt="d")
    row("False Negatives (OT pairs missed)",  prf["fn"],              fmt="d")
    row("Precision",                          prf["precision"])
    row("Adjusted recall (accounting for unmapped entries)",  adjusted_recall)
    row("F1 Score",                           prf["f1"])

    # -- 2. Score / Probability statistics ---------------
    section("2. Score & Probability Statistics")
    stats = score_stats(mapped)
    ot  = stats["in_ot"]
    not_ot = stats["not_in_ot"]

    header = f"  {'Metric':<38} {'In OT':>10}  {'Not in OT':>10}"
    print(header)
    print("  " + "-" * 62)

    def cmp_row(label, key, fmt=".4f"):
        v1 = ot[key];  v1s = f"{v1:{fmt}}" if not np.isnan(v1) else "N/A"
        v2 = not_ot[key]; v2s = f"{v2:{fmt}}" if not np.isnan(v2) else "N/A"
        print(f"  {label:<38} {v1s:>10}  {v2s:>10}")

    cmp_row(f"Count (n)",                           "n",                    fmt="d")
    cmp_row("Mean of relations avg_probability",     "avg_probability")
    cmp_row("Median of relations avg_probability",   "median_avg_probability")
    cmp_row("Mean of relations psr_probability",     "psr_probability")
    cmp_row("Median of relations psr_probability",   "median_psr_probability")
    cmp_row("Mean of article_count",                 "mean_article_count",   fmt=".2f")
    cmp_row("Median of article_count",               "median_article_count", fmt=".1f")
    cmp_row("Max  of article_count",                 "max_article_count",    fmt=".0f")

    # -- 4. Save results to file --------------------------
    stem = Path(path).stem
    out_path = f"results/{stem}_evaluation.txt"

    import io, contextlib
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        print(f"\nLoading: {path}")
        print(f"Total entries in file:  {len(data):,}")
        print(f"Entries with mapping_success=True: {len(mapped):,}")
        if total_positives is not None:
            print(f"Inferred phase: {phase_label}  ->  {total_positives:,} approved OT pairs (ground truth)")

        section("1. Precision - Recall - F1")
        row("Total entries in file",                 len(data),            fmt="d")
        row("Total mapped entries",               prf["total_mapped"],    fmt="d")
        if prf["total_positives"] is not None:
            row("Total OT positives (ground truth)",  prf["total_positives"], fmt="d")
        row("True Positives  (in OT = True)",     prf["tp"],              fmt="d")
        row("False Positives (in OT = False)",    prf["fp"],              fmt="d")
        row("False Negatives (OT pairs missed)",  prf["fn"],              fmt="d")
        row("Precision",                          prf["precision"])
        row("Adjusted recall (accounting for unmapped entries)",  adjusted_recall)
        row("F1 Score",                           prf["f1"])

        section("2. Score & Probability Statistics")
        print(f"  {'Metric':<38} {'In OT':>10}  {'Not in OT':>10}")
        print("  " + "-" * 62)
        for label, key, fmt in [
            ("Count (n)",                    "n",                    "d"),
            ("Mean of avg_probability",      "avg_probability",      ".4f"),
            ("Median of avg_probability",    "median_avg_probability",".4f"),
            ("Mean of psr_probability",      "psr_probability",      ".4f"),
            ("Median of psr_probability",    "median_psr_probability",".4f"),
            ("Max  of psr_probability",      "max_psr_prob",         ".4f"),
            ("Mean of article_count",        "mean_article_count",   ".2f"),
            ("Median of article_count",      "median_article_count", ".1f"),
            ("Max  of article_count",        "max_article_count",    ".0f"),
        ]:
            v1, v2 = ot[key], not_ot[key]
            v1s = f"{v1:{fmt}}" if not (isinstance(v1, float) and np.isnan(v1)) else "N/A"
            v2s = f"{v2:{fmt}}" if not (isinstance(v2, float) and np.isnan(v2)) else "N/A"
            print(f"  {label:<38} {v1s:>10}  {v2s:>10}")

    results_text = buffer.getvalue()
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(results_text)
    print(f"\n  Results saved to: {out_path}")

    # -- 5. Plots -----------------------------------------
    plot_probabilities(mapped, stem)
    plot_article_counts(mapped, stem)

    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()