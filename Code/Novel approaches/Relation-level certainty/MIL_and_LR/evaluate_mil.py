"""
Evaluation script for MIL predictions vs OpenTargets ground truth.

Mirrors evaluate_ikraph.py but uses MIL model confidence (mil_probability)
as the single predicted-probability field.

Expected input JSON (produced by attention_based_MIL.py --save-predictions):
    list of dicts, each containing:
        relation_key, drug_id, disease_id,
        in_opentargets (bool), ot_max_phase,
        article_count (int), mil_probability (float in [0, 1]),
        mil_logit (float, binary mode only)

Usage:
    python evaluate_mil.py --predictions path/to/preds.json
    python evaluate_mil.py --predictions preds.json --threshold 0.5 --bins 1 5 20 100
"""

import argparse
import io
import contextlib
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------
# Helpers
# ----------------------------------------------

def load_predictions(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of prediction dicts, got {type(data)}")
    return data


def safe_mean(values):
    return float(np.mean(values)) if values else float("nan")


def safe_max(values):
    return float(np.max(values)) if values else float("nan")


def safe_min(values):
    return float(np.min(values)) if values else float("nan")


def section(title: str):
    width = 64
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def row(label: str, value, fmt=".4f"):
    if isinstance(value, float) and not np.isnan(value):
        print(f"  {label:<46} {value:{fmt}}")
    else:
        print(f"  {label:<46} {value}")


# ----------------------------------------------
# Metrics
# ----------------------------------------------

def precision_recall_f1(entries: list[dict], threshold: float) -> dict:
    """
    Treat in_opentargets == True as the positive class.
    Predicted-positive iff mil_probability > threshold.

    TP  = predicted_positive & in_opentargets
    FP  = predicted_positive & not in_opentargets
    FN  = not predicted_positive & in_opentargets
    TN  = not predicted_positive & not in_opentargets
    """
    tp = fp = fn = tn = 0
    for e in entries:
        prob = e.get("mil_probability")
        label = e.get("in_opentargets")
        if prob is None or label is None:
            continue
        pred = float(prob) > threshold
        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
        elif not pred and label:
            fn += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision and recall and precision + recall) else float("nan"))
    accuracy = (tp + tn) / n if n else float("nan")
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": accuracy, "threshold": threshold,
    }


def threshold_sweep(entries: list[dict],
                    thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """Compute precision/recall/F1 across a range of thresholds."""
    return [precision_recall_f1(entries, t) for t in thresholds]


def confidence_stats(entries: list[dict]) -> dict:
    """Mean/max/min of MIL confidence and article_count split by in_opentargets."""
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def extract(subset, field):
        return [e[field] for e in subset
                if e.get(field) is not None]

    return {
        "in_ot": {
            "n":                  len(pos),
            "mean_mil_prob":      safe_mean(extract(pos, "mil_probability")),
            "max_mil_prob":       safe_max(extract(pos, "mil_probability")),
            "min_mil_prob":       safe_min(extract(pos, "mil_probability")),
            "std_mil_prob":       float(np.std(extract(pos, "mil_probability")))
                                  if extract(pos, "mil_probability") else float("nan"),
            "mean_article_count": safe_mean(extract(pos, "article_count")),
            "max_article_count":  safe_max(extract(pos, "article_count")),
        },
        "not_in_ot": {
            "n":                  len(neg),
            "mean_mil_prob":      safe_mean(extract(neg, "mil_probability")),
            "max_mil_prob":       safe_max(extract(neg, "mil_probability")),
            "min_mil_prob":       safe_min(extract(neg, "mil_probability")),
            "std_mil_prob":       float(np.std(extract(neg, "mil_probability")))
                                  if extract(neg, "mil_probability") else float("nan"),
            "mean_article_count": safe_mean(extract(neg, "article_count")),
            "max_article_count":  safe_max(extract(neg, "article_count")),
        },
    }


def loss_measures(entries: list[dict]) -> dict:
    """
    Calibration / discrimination metrics using mil_probability as predicted
    probability and in_opentargets as the binary label.
    """
    labels, probs = [], []
    for e in entries:
        label = e.get("in_opentargets")
        prob  = e.get("mil_probability")
        if label is None or prob is None:
            continue
        labels.append(int(bool(label)))
        probs.append(float(prob))

    if not labels:
        return {"n": 0,
                "log_loss": float("nan"), "brier": float("nan"),
                "mae": float("nan"), "auc_roc": float("nan")}

    y = np.array(labels, dtype=float)
    p = np.array(probs,  dtype=float)
    eps = 1e-7
    p_clip = np.clip(p, eps, 1 - eps)
    log_loss = -np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip))
    brier = np.mean((p - y) ** 2)
    mae = np.mean(np.abs(p - y))

    # AUROC via Mann-Whitney U
    pos_probs = p[y == 1]
    neg_probs = p[y == 0]
    if len(pos_probs) > 0 and len(neg_probs) > 0:
        scores = np.concatenate([pos_probs, neg_probs])
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(order) + 1)
        pos_ranks = ranks[:len(pos_probs)]
        auc = float((pos_ranks.sum() - len(pos_probs) * (len(pos_probs) + 1) / 2)
                    / (len(pos_probs) * len(neg_probs)))
    else:
        auc = float("nan")

    return {"n": len(labels),
            "log_loss": float(log_loss), "brier": float(brier),
            "mae": float(mae), "auc_roc": auc}


# ----------------------------------------------
# Plots
# ----------------------------------------------

def _ensure_results_dir(stem: str) -> str:
    out_dir = "results"
    Path(out_dir).mkdir(exist_ok=True)
    return out_dir


def plot_mil_probability(entries: list[dict], stem: str):
    """Box + violin plots of mil_probability split by in_opentargets.
    Rendered as a single figure with two subfigures sharing a y-axis.
    """
    out_dir = _ensure_results_dir(stem)
    pos = [e["mil_probability"] for e in entries
           if e.get("in_opentargets") is True and e.get("mil_probability") is not None]
    neg = [e["mil_probability"] for e in entries
           if e.get("in_opentargets") is False and e.get("mil_probability") is not None]
    plot_data = [pos, neg]
    n_counts  = [len(pos), len(neg)]
    means     = [np.mean(d) if d else float("nan") for d in plot_data]
    labels = ["In OpenTargets", "Not in OpenTargets"]
    colors = ["#2ecc71", "#e74c3c"]
    positions = [0.6, 1.4]

    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    fig.suptitle("Attention-based MIL Model (no article count)", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.95, "Predicted Probability by OpenTargets Label",
            ha="center", va="top", fontsize=10)
    for ax, plot_type in zip(axes, ("box", "violin")):
        if plot_type == "box":
            bp = ax.boxplot(plot_data, positions=positions, patch_artist=True,
                            medianprops=dict(color="black", linewidth=2),
                            flierprops=dict(marker="o", markersize=2, alpha=0.3),
                            widths=0.5)
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        else:
            parts = ax.violinplot(plot_data, positions=positions,
                                  showmedians=True, showextrema=True,
                                  widths=0.55)
            for pc, color in zip(parts["bodies"], colors):
                pc.set_facecolor(color)
                pc.set_alpha(0.7)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(2)
        
        for x_pos, mean_val in zip(positions, means):
            if not np.isnan(mean_val):
                ax.scatter(x_pos, mean_val, marker="X", s=100,
                           color="white", edgecolors="black", linewidths=1.5,
                           zorder=5, label="Mean" if x_pos == positions[0] else "")
        ax.legend(fontsize=9, loc="upper right")
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [f"{lbl}\n(n={n:,})" for lbl, n in zip(labels, n_counts)],
            fontsize=9)
        ax.set_xlim(positions[0] - 0.5, positions[-1] + 0.5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks(np.arange(0.0, 1.01, 0.1))
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    # Shared y-axis label on the left subplot only
    axes[0].set_ylabel("Model Certainty", fontsize=10)
    axes[1].tick_params(labelleft=False)

    plt.tight_layout()
    out_path = f"{out_dir}/{stem}_mil_probability.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved to:    {out_path}")

# ----------------------------------------------
# Main
# ----------------------------------------------

def _emit_report(entries, prf, sweep, stats, loss, total_in_input, threshold):
    """Build the text report; called once for stdout and once for the file."""
    print(f"Total predictions in file: {total_in_input:,}")
    print(f"Entries with valid label & probability: "
          f"{prf['tp'] + prf['fp'] + prf['fn'] + prf['tn']:,}")

    section(f"1. Precision - Recall - F1 (threshold = {threshold})")
    row("True Positives  (predicted ≥ thr & in OT)", prf["tp"], fmt="d")
    row("False Positives (predicted ≥ thr & not in OT)", prf["fp"], fmt="d")
    row("False Negatives (predicted < thr & in OT)", prf["fn"], fmt="d")
    row("True Negatives  (predicted < thr & not in OT)", prf["tn"], fmt="d")
    row("Accuracy", prf["accuracy"])
    row("Precision", prf["precision"])
    row("Recall", prf["recall"])
    row("F1 Score", prf["f1"])

    section("2. Threshold sweep")
    print(f"  {'threshold':>9s}  {'TP':>6s}  {'FP':>6s}  {'FN':>6s}  "
          f"{'precision':>9s}  {'recall':>9s}  {'F1':>7s}")
    for r in sweep:
        print(f"  {r['threshold']:>9.2f}  "
              f"{r['tp']:>6d}  {r['fp']:>6d}  {r['fn']:>6d}  "
              f"{r['precision']:>9.4f}  {r['recall']:>9.4f}  {r['f1']:>7.4f}")

    section("3. MIL Confidence Statistics (split by OpenTargets)")
    ot, not_ot = stats["in_ot"], stats["not_in_ot"]
    print(f"  {'Metric':<38} {'In OT':>10}  {'Not in OT':>10}")
    print("  " + "-" * 62)
    for label, key, fmt in [
        ("Count (n)",                "n",                  "d"),
        ("Mean MIL probability",     "mean_mil_prob",      ".4f"),
        ("Max MIL probability",      "max_mil_prob",       ".4f"),
        ("Min MIL probability",      "min_mil_prob",       ".4f"),
        ("Std MIL probability",      "std_mil_prob",       ".4f"),
        ("Mean article_count",       "mean_article_count", ".2f"),
        ("Max article_count",        "max_article_count",  ".0f"),
    ]:
        v1, v2 = ot[key], not_ot[key]
        v1s = f"{v1:{fmt}}" if not (isinstance(v1, float) and np.isnan(v1)) else "N/A"
        v2s = f"{v2:{fmt}}" if not (isinstance(v2, float) and np.isnan(v2)) else "N/A"
        print(f"  {label:<38} {v1s:>10}  {v2s:>10}")

    mean_gap = stats["in_ot"]["mean_mil_prob"] - stats["not_in_ot"]["mean_mil_prob"]
    print(f"\n  → Δ mean MIL probability (in OT − not in OT) = {mean_gap:+.4f}")
    print(f"    Positive gap = model assigns higher confidence to OT relations.")

    section("4. Calibration / Discrimination measures")
    row("Entries with both label & probability", loss["n"], fmt="d")
    row("Binary Cross-Entropy (Log Loss)", loss["log_loss"])
    row("Brier Score", loss["brier"])
    row("Mean Absolute Error (MAE)", loss["mae"])
    row("AUC-ROC", loss["auc_roc"])
    print("\n  Interpretation:")
    print("  * Log Loss  — lower is better; 0.693 = random (50/50)")
    print("  * Brier     — lower is better; 0 = perfect, 0.25 = random")
    print("  * MAE       — lower is better; mean |p − y|")
    print("  * AUC-ROC   — higher is better; 0.5 = random, 1.0 = perfect")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True,
                        help="JSON file written by --save-predictions")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for binary precision/recall/F1 (default 0.5)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip writing PNG plots")
    
    args = parser.parse_args()

    path = args.predictions
    print(f"\nLoading predictions: {path}")
    entries = load_predictions(path)
    total_in_input = len(entries)
    print(f"Total predictions in file: {total_in_input:,}")

    # Filter to entries with both prob and label present
    entries = [e for e in entries
               if e.get("mil_probability") is not None
               and e.get("in_opentargets") is not None]
    if not entries:
        print("No usable predictions (need both mil_probability and in_opentargets).")
        sys.exit(0)

    prf   = precision_recall_f1(entries, args.threshold)
    sweep = threshold_sweep(entries)
    stats = confidence_stats(entries)
    loss  = loss_measures(entries)

    _emit_report(entries, prf, sweep, stats, loss, total_in_input, args.threshold)

    stem = Path(path).stem
    out_dir = _ensure_results_dir(stem)
    out_text = f"{out_dir}/{stem}_evaluation.txt"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"Predictions file: {path}")
        _emit_report(entries, prf, sweep, stats, loss, total_in_input, args.threshold)
    with open(out_text, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print(f"\n  Text report saved to: {out_text}")

    if not args.no_plots:
        plot_mil_probability(entries, stem)

    print("\n" + "=" * 64 + "\n")


if __name__ == "__main__":
    main()