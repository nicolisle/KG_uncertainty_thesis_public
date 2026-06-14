"""
plot_confusion_matrix.py — Plot confusion matrix from evaluation results.

Usage:
    # From a saved evaluation JSON
    python plot_confusion_matrix.py --json results/eval_external_pubmedbert_20260420_143022.json

    # Normalize the matrix (show percentages instead of counts)
    python plot_confusion_matrix.py --json results/eval_external_pubmedbert.json --normalize
"""

import os

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")    # non-interactive backend for server use
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def plot_confusion_matrix(cm, labels, title="Confusion Matrix",
                          normalize=False, output_path="confusion_matrix.png",
                          metrics_text=None):
    """
    Plot a styled confusion matrix and save to file.

    Args:
        cm:          2D list or numpy array of shape (n_classes, n_classes)
        labels:      list of class names
        title:       plot title
        normalize:   if True, show row-normalized percentages
        output_path: where to save the figure
        metrics_text: optional string to display below the plot (e.g. accuracy, F1)
    """
    cm = np.array(cm)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_display = np.divide(cm, row_sums, where=row_sums != 0,
                               out=np.zeros_like(cm, dtype=float))
        fmt = ".1%"
        title += " (Normalized)"
    else:
        cm_display = cm.astype(float)
        fmt = None   # we'll format manually to show both count and %

    n = len(labels)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Color map
    cmap = plt.cm.Blues
    im = ax.imshow(cm_display, interpolation="nearest", cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Ticks
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Cell annotations
    row_sums = np.array(cm).sum(axis=1, keepdims=True)
    thresh = cm_display.max() / 2.0

    for i in range(n):
        for j in range(n):
            count = cm[i][j]
            pct = count / row_sums[i][0] * 100 if row_sums[i][0] > 0 else 0

            if normalize:
                text = f"{pct:.1f}%"
            else:
                text = f"{count}\n({pct:.1f}%)"

            color = "white" if cm_display[i, j] > thresh else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label", fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)

    # Optional metrics text below plot
    if metrics_text:
        fig.text(0.5, 0.01, metrics_text, ha="center", fontsize=11,
                 style="italic", color="gray")

    plt.tight_layout()
    if metrics_text:
        plt.subplots_adjust(bottom=0.15)

    # Handle Windows 260-char path limit
    abs_path = os.path.abspath(output_path)
    if len(abs_path) > 250:
        # Shorten filename to stay under limit
        dirname = os.path.dirname(output_path)
        ext = os.path.splitext(output_path)[1]
        short_name = os.path.basename(output_path)[:40] + ext
        output_path = os.path.join(dirname, short_name) if dirname else short_name
        print(f"  WARNING: Path too long, shortened to: {output_path}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Confusion matrix saved → {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    JSON_PATH = "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Novel approaches\\Sentence-based uncertainty\\BERT-based_approaches\\GENIA\\Multitask_learning_factuality_polarity\\Evaluate_model_on_Factuality\\results\\eval_external.json"  
    # Plot options
    parser.add_argument("--normalize", action="store_true",
                        help="Show row-normalized percentages")
    parser.add_argument("--output", type=str, default=None,
                        help="Output image path (default: auto-generated)")
    parser.add_argument("--title", type=str, default=None,
                        help="Custom plot title")

    args = parser.parse_args()

    if True:
        # ---- Load from saved JSON ----
        with open(JSON_PATH) as f:
            result = json.load(f)

        cm     = result["confusion_matrix"]
        labels = result["confusion_labels"]
        model  = result.get("model", "unknown")
        acc    = result.get("metrics", {}).get("accuracy", 0)
        f1     = result.get("metrics", {}).get("macro_f1", 0)

        title = args.title or f"Confusion Matrix — {model.upper()}"
        metrics_text = f"Accuracy: {acc:.4f}  |  Macro-F1: {f1:.4f}"

        default_output = JSON_PATH.replace(".json", "_cm.png")

    output_path = args.output or default_output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    plot_confusion_matrix(
        cm=cm,
        labels=labels,
        title=title,
        normalize=args.normalize,
        output_path=output_path,
        metrics_text=metrics_text,
    )


if __name__ == "__main__":
    main()