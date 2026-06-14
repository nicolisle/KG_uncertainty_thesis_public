"""
Evaluation script for iKraph drug-disease relations vs OpenTargets ground truth.
"""

import json
import re
import sys
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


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
    """Compute avg/max score, probability, and article_count split by in_opentargets."""
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def extract(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    return {
        "in_ot": {
            "avg_score":           safe_mean(extract(pos, "avg_score")),
            "max_score":           safe_mean(extract(pos, "max_score")),
            "avg_probability":     safe_mean(extract(pos, "avg_probability")),
            "max_probability":     safe_mean(extract(pos, "max_probability")),
            "max_score_max":       safe_max(extract(pos, "max_score")),
            "max_prob_max":        safe_max(extract(pos, "max_probability")),
            "mean_article_count":  safe_mean(extract(pos, "article_count")),
            "max_article_count":   safe_max(extract(pos, "article_count")),
            "n":                   len(pos),
        },
        "not_in_ot": {
            "avg_score":           safe_mean(extract(neg, "avg_score")),
            "max_score":           safe_mean(extract(neg, "max_score")),
            "avg_probability":     safe_mean(extract(neg, "avg_probability")),
            "max_probability":     safe_mean(extract(neg, "max_probability")),
            "max_score_max":       safe_max(extract(neg, "max_score")),
            "max_prob_max":        safe_max(extract(neg, "max_probability")),
            "mean_article_count":  safe_mean(extract(neg, "article_count")),
            "max_article_count":   safe_max(extract(neg, "article_count")),
            "n":                   len(neg),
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
# Plots
# ----------------------------------------------

def plot_scores(entries: list[dict], stem: str):
    """
    Save box plots and violin plots of avg_score and max_score,
    split by in_opentargets (True vs False).
    Produces two PNG files:
        <stem>_boxplot_scores.png
        <stem>_violinplot_scores.png
    """
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def vals(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    groups = {
        "Average Score (avg_score)": {
            "In OpenTargets":     vals(pos, "avg_score"),
            "Not in OpenTargets": vals(neg, "avg_score"),
        },
        "Max Score (max_score)": {
            "In OpenTargets":     vals(pos, "max_score"),
            "Not in OpenTargets": vals(neg, "max_score"),
        },
    }

    labels = ["In OpenTargets", "Not in OpenTargets"]
    colors = ["#2ecc71", "#e74c3c"]

    for plot_type in ("box", "violin"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        fig.suptitle(
            f"iKraph Score Distribution: In OpenTargets vs Not\n({stem})",
            fontsize=13, fontweight="bold"
        )

        for ax, (title, group) in zip(axes, groups.items()):
            plot_data = [group[lbl] for lbl in labels]
            n_counts  = [len(group[lbl]) for lbl in labels]

            means = [np.mean(d) if d else float("nan") for d in plot_data]

            if plot_type == "box":
                bp = ax.boxplot(
                    plot_data,
                    patch_artist=True,
                    medianprops=dict(color="black", linewidth=2),
                    flierprops=dict(marker="o", markersize=2, alpha=0.3),
                    widths=0.5,
                )
                for patch, color in zip(bp["boxes"], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                # Plot mean as a white X with black edge
                for x_pos, mean_val in enumerate(means, start=1):
                    if not np.isnan(mean_val):
                        ax.scatter(x_pos, mean_val, marker="X", s=100,
                                   color="white", edgecolors="black",
                                   linewidths=1.5, zorder=5, label="Mean" if x_pos == 1 else "")

            else:  # violin
                parts = ax.violinplot(
                    plot_data,
                    positions=[1, 2],
                    showmedians=True,
                    showextrema=True,
                )
                for pc, color in zip(parts["bodies"], colors):
                    pc.set_facecolor(color)
                    pc.set_alpha(0.7)
                parts["cmedians"].set_color("black")
                parts["cmedians"].set_linewidth(2)
                # Plot mean as a white X with black edge
                for x_pos, mean_val in enumerate(means, start=1):
                    if not np.isnan(mean_val):
                        ax.scatter(x_pos, mean_val, marker="X", s=100,
                                   color="white", edgecolors="black",
                                   linewidths=1.5, zorder=5, label="Mean" if x_pos == 1 else "")

            ax.legend(fontsize=9, loc="upper right")
            ax.set_xticks([1, 2])
            ax.set_xticklabels(
                [f"{lbl}\n(n={n:,})" for lbl, n in zip(labels, n_counts)],
                fontsize=10
            )
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_ylabel("Score", fontsize=10)
            ax.yaxis.grid(True, linestyle="--", alpha=0.5)
            ax.set_axisbelow(True)

        plt.tight_layout()
        out_path = f"results/{stem}_{plot_type}plot_scores.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Plot saved to:    {out_path}")

def plot_probabilities(entries: list[dict], stem: str):
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def vals(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    groups = {
        "Average Probability (avg_probability)": {
            "In OpenTargets":     vals(pos, "avg_probability"),
            "Not in OpenTargets": vals(neg, "avg_probability"),
        },
        "Max Probability (max_probability)": {
            "In OpenTargets":     vals(pos, "max_probability"),
            "Not in OpenTargets": vals(neg, "max_probability"),
        },
    }

    labels = ["In OpenTargets", "Not in OpenTargets"]
    colors = ["#2ecc71", "#e74c3c"]

    for plot_type in ("box", "violin"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        fig.suptitle(
            f"iKraph Probability Distribution: In OpenTargets vs Not\n({stem})",
            fontsize=13, fontweight="bold"
        )

        for ax, (title, group) in zip(axes, groups.items()):
            plot_data = [group[lbl] for lbl in labels]
            n_counts  = [len(group[lbl]) for lbl in labels]

            means = [np.mean(d) if d else float("nan") for d in plot_data]

            if plot_type == "box":
                bp = ax.boxplot(
                    plot_data,
                    patch_artist=True,
                    medianprops=dict(color="black", linewidth=2),
                    flierprops=dict(marker="o", markersize=2, alpha=0.3),
                    widths=0.5,
                )
                for patch, color in zip(bp["boxes"], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                # Plot mean as a white X with black edge
                for x_pos, mean_val in enumerate(means, start=1):
                    if not np.isnan(mean_val):
                        ax.scatter(x_pos, mean_val, marker="X", s=100,
                                   color="white", edgecolors="black",
                                   linewidths=1.5, zorder=5, label="Mean" if x_pos == 1 else "")

            else:  # violin
                parts = ax.violinplot(
                    plot_data,
                    positions=[1, 2],
                    showmedians=True,
                    showextrema=True,
                )
                for pc, color in zip(parts["bodies"], colors):
                    pc.set_facecolor(color)
                    pc.set_alpha(0.7)
                parts["cmedians"].set_color("black")
                parts["cmedians"].set_linewidth(2)
                # Plot mean as a white X with black edge
                for x_pos, mean_val in enumerate(means, start=1):
                    if not np.isnan(mean_val):
                        ax.scatter(x_pos, mean_val, marker="X", s=100,
                                   color="white", edgecolors="black",
                                   linewidths=1.5, zorder=5, label="Mean" if x_pos == 1 else "")

            ax.legend(fontsize=9, loc="upper right")
            ax.set_xticks([1, 2])
            ax.set_xticklabels(
                [f"{lbl}\n(n={n:,})" for lbl, n in zip(labels, n_counts)],
                fontsize=10
            )
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_ylabel("Probability", fontsize=10)
            ax.yaxis.grid(True, linestyle="--", alpha=0.5)
            ax.set_axisbelow(True)

        plt.tight_layout()
        out_path = f"results/{stem}_{plot_type}plot_probabilities.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Plot saved to:    {out_path}")


def plot_article_counts(entries: list[dict], stem: str):
    """
    Save box plots and violin plots of article_count,
    split by in_opentargets (True vs False).
    Produces two PNG files:
        <stem>_boxplot_article_counts.png
        <stem>_violinplot_article_counts.png
    """
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def vals(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    labels = ["In OpenTargets", "Not in OpenTargets"]
    colors = ["#2ecc71", "#e74c3c"]

    for plot_type in ("box", "violin"):
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))
        fig.suptitle(
            f"iKraph Article Count Distribution: In OpenTargets vs Not\n({stem})",
            fontsize=13, fontweight="bold"
        )

        plot_data = [vals(pos, "article_count"), vals(neg, "article_count")]
        n_counts  = [len(d) for d in plot_data]
        means     = [np.mean(d) if d else float("nan") for d in plot_data]

        if plot_type == "box":
            bp = ax.boxplot(
                plot_data,
                patch_artist=True,
                medianprops=dict(color="black", linewidth=2),
                flierprops=dict(marker="o", markersize=2, alpha=0.3),
                widths=0.5,
            )
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            for x_pos, mean_val in enumerate(means, start=1):
                if not np.isnan(mean_val):
                    ax.scatter(x_pos, mean_val, marker="X", s=100,
                               color="white", edgecolors="black",
                               linewidths=1.5, zorder=5, label="Mean" if x_pos == 1 else "")

        else:  # violin
            parts = ax.violinplot(
                plot_data,
                positions=[1, 2],
                showmedians=True,
                showextrema=True,
            )
            for pc, color in zip(parts["bodies"], colors):
                pc.set_facecolor(color)
                pc.set_alpha(0.7)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(2)
            for x_pos, mean_val in enumerate(means, start=1):
                if not np.isnan(mean_val):
                    ax.scatter(x_pos, mean_val, marker="X", s=100,
                               color="white", edgecolors="black",
                               linewidths=1.5, zorder=5, label="Mean" if x_pos == 1 else "")

        ax.legend(fontsize=9, loc="upper right")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(
            [f"{lbl}\n(n={n:,})" for lbl, n in zip(labels, n_counts)],
            fontsize=10
        )
        ax.set_title("Article Count (article_count)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Article Count", fontsize=10)
        ax.set_ylim(0, 2000)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        plt.tight_layout()
        out_path = f"results/{stem}_{plot_type}plot_article_counts.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Plot saved to:    {out_path}")


# ----------------------------------------------
# Main
# ----------------------------------------------

def main():
    path = r"C:\Users\Nicol\OneDrive\Datalogi\10. Semester\Code\KG_uncertainty_thesis\Novel approaches\Sentence-based uncertainty\BERT-based_approaches\ikraph_drug_disease_opentargets_merged_annotated.json"  
    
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

    cmp_row(f"Count (n)",                         "n",                  fmt="d")
    cmp_row("Mean of relations avg_score",         "avg_score",          fmt=".2f") #Average of avg_score of relations in OT/not in OT
    cmp_row("Mean of relations max_score",         "max_score",          fmt=".2f")
    cmp_row("Mean of relations avg_probability",   "avg_probability")
    cmp_row("Mean of relations max_probability",   "max_probability")
    cmp_row("Mean of article_count",               "mean_article_count", fmt=".2f")
    cmp_row("Max  of article_count",               "max_article_count",  fmt=".0f")

    # # -- 3. Loss measures ---------------------------------
    # section("3. Loss Measures  (label=in_opentargets, score=avg_probability)")
    # loss = loss_measures(mapped)
    # row("Entries with both label & prob", loss["n"], fmt="d")
    # row("Binary Cross-Entropy (Log Loss)", loss["log_loss"])
    # row("Brier Score",                     loss["brier"])
    # row("Mean Absolute Error (MAE)",       loss["mae"])
    # row("AUC-ROC",                         loss["auc_roc"])

    # print("\n  Interpretation guide:")
    # print("  * Log Loss  - lower is better; 0.693 = random baseline (50/50)")
    # print("  * Brier     - lower is better; 0 = perfect, 0.25 = random")
    # print("  * MAE       - lower is better; avg absolute prob error per entry")
    # print("  * AUC-ROC   - higher is better; 0.5 = random, 1.0 = perfect")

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
            ("Count (n)",                  "n",                  "d"),
            ("Mean of avg_score",          "avg_score",          ".2f"), #Average of avg_score of relations in OT/not in OT
            ("Mean of max_score",          "max_score",          ".2f"),
            ("Max  of max_score",          "max_score_max",      ".2f"),
            ("Mean of avg_probability",    "avg_probability",    ".4f"),
            ("Mean of max_probability",    "max_probability",    ".4f"),
            ("Max  of max_probability",    "max_prob_max",       ".4f"),
            ("Mean of article_count",      "mean_article_count", ".2f"),
            ("Max  of article_count",      "max_article_count",  ".0f"),
        ]:
            v1, v2 = ot[key], not_ot[key]
            v1s = f"{v1:{fmt}}" if not (isinstance(v1, float) and np.isnan(v1)) else "N/A"
            v2s = f"{v2:{fmt}}" if not (isinstance(v2, float) and np.isnan(v2)) else "N/A"
            print(f"  {label:<38} {v1s:>10}  {v2s:>10}")

        # section("3. Loss Measures  (label=in_opentargets, score=avg_probability)")
        # row("Entries with both label & prob", loss["n"], fmt="d")
        # row("Binary Cross-Entropy (Log Loss)", loss["log_loss"])
        # row("Brier Score",                     loss["brier"])
        # row("Mean Absolute Error (MAE)",       loss["mae"])
        # row("AUC-ROC",                         loss["auc_roc"])
        # print("\n  Interpretation guide:")
        # print("  * Log Loss  - lower is better; 0.693 = random baseline (50/50)")
        # print("  * Brier     - lower is better; 0 = perfect, 0.25 = random")
        # print("  * MAE       - lower is better; avg absolute prob error per entry")
        # print("  * AUC-ROC   - higher is better; 0.5 = random, 1.0 = perfect")
        # print("\n" + "=" * 60 + "\n")

    results_text = buffer.getvalue()
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(results_text)
    print(f"\n  Results saved to: {out_path}")

    # -- 5. Plots -----------------------------------------
    plot_scores(mapped, stem)
    plot_probabilities(mapped, stem)
    plot_article_counts(mapped, stem)

    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()