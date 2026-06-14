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
# Pre-processing
# ----------------------------------------------

def attach_certainty_stats(data: list[dict]) -> list[dict]:
    """
    For each relation, compute avg_final_certainty and max_final_certainty
    from the final_certainty field on each article, and attach them to the
    relation dict so downstream stats/plots can treat them like avg_probability.
    """
    for entry in data:
        values = [
            a["final_certainty"]
            for a in entry.get("articles") or []
            if a.get("final_certainty") is not None
        ]
        entry["avg_final_certainty"] = float(np.mean(values))  if values else None
        entry["max_final_certainty"] = float(np.max(values))   if values else None
    return data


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
            "avg_final_certainty": safe_mean(extract(pos, "avg_final_certainty")),
            "max_final_certainty": safe_mean(extract(pos, "max_final_certainty")),
            "max_final_cert_max":  safe_max(extract(pos, "max_final_certainty")),
            "n":                   len(pos),
        },
        "not_in_ot": {
            "avg_final_certainty": safe_mean(extract(neg, "avg_final_certainty")),
            "max_final_certainty": safe_mean(extract(neg, "max_final_certainty")),
            "max_final_cert_max":  safe_max(extract(neg, "max_final_certainty")),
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


def plot_final_certainty(entries: list[dict], stem: str):
    """
    Save box plots and violin plots of avg_final_certainty and max_final_certainty,
    split by in_opentargets (True vs False).
    """
    pos = [e for e in entries if e.get("in_opentargets") is True]
    neg = [e for e in entries if e.get("in_opentargets") is False]

    def vals(subset, field):
        return [e[field] for e in subset if e.get(field) is not None]

    groups = {
        "Average Final Certainty (avg_final_certainty)": {
            "In OpenTargets":     vals(pos, "avg_final_certainty"),
            "Not in OpenTargets": vals(neg, "avg_final_certainty"),
        },
        "Max Final Certainty (max_final_certainty)": {
            "In OpenTargets":     vals(pos, "max_final_certainty"),
            "Not in OpenTargets": vals(neg, "max_final_certainty"),
        },
    }

    labels = ["In OpenTargets", "Not in OpenTargets"]
    colors = ["#2ecc71", "#e74c3c"]

    for plot_type in ("box", "violin"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        fig.suptitle(
            f"iKraph Final Certainty Distribution: In OpenTargets vs Not\n({stem})",
            fontsize=13, fontweight="bold"
        )

        for ax, (title, group) in zip(axes, groups.items()):
            plot_data = [group[lbl] for lbl in labels]
            n_counts  = [len(group[lbl]) for lbl in labels]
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
            else:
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
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_ylabel("Final Certainty", fontsize=10)
            ax.set_ylim(0, 1)
            ax.yaxis.grid(True, linestyle="--", alpha=0.5)
            ax.set_axisbelow(True)

        plt.tight_layout()
        out_path = f"results/{stem}_{plot_type}plot_final_certainty.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Plot saved to:    {out_path}")





# ----------------------------------------------
# Contingency table
# ----------------------------------------------

CERTAINTY_ORDER  = ["Certain", "Probable", "Doubtful"]
FACTUALITY_ORDER = ["Fact", "Probable", "Possible", "Uncommitted"]


def label_contingency(entries: list[dict], field: str) -> dict:
    """
    Count evidence sentences by (in_opentargets, <field>).
    Returns {True: Counter, False: Counter}
    """
    from collections import Counter
    table = {True: Counter(), False: Counter()}
    for entry in entries:
        in_ot = entry.get("in_opentargets") is True
        for article in entry.get("articles") or []:
            for sentence in article.get("evidence_sentences") or []:
                label = (sentence.get(field) or "Unknown").strip()
                table[in_ot][label] += 1
    return table


def certainty_contingency(entries: list[dict]) -> dict:
    return label_contingency(entries, "certainty_label")


def factuality_contingency(entries: list[dict]) -> dict:
    return label_contingency(entries, "factuality_label")


def print_contingency(table: dict, order: list = None) -> str:
    if order is None:
        order = CERTAINTY_ORDER
    targets = [("In OpenTargets",     True),
               ("Not in OpenTargets", False)]
    labels  = order + sorted(
        k for k in set(list(table[True].keys()) + list(table[False].keys()))
        if k not in order
    )

    col_w = 18
    header = f"  {'':26}" + "".join(f"{l:>{col_w}}" for l in labels) + f"{'Total':>{col_w}}"
    sep    = "  " + "-" * (26 + col_w * (len(labels) + 1))

    lines = [header, sep]
    totals_by_label = {l: 0 for l in labels}
    grand_total = 0

    for name, key in targets:
        row_total = sum(table[key].values())
        grand_total += row_total
        pcts = []
        for l in labels:
            n = table[key][l]
            totals_by_label[l] += n
            pcts.append(f"{n:,} ({n/row_total*100:.1f}%)" if row_total else "-")
        lines.append(
            f"  {name:<26}" +
            "".join(f"{p:>{col_w}}" for p in pcts) +
            f"{row_total:>{col_w},}"
        )

    lines.append(sep)
    lines.append(
        f"  {'Total':<26}" +
        "".join(f"{totals_by_label[l]:>{col_w},}" for l in labels) +
        f"{grand_total:>{col_w},}"
    )

    text = "\n".join(lines)
    print(text)
    return text


def plot_contingency(table: dict, stem: str, title: str = "Certainty", order: list = None, suffix: str = "certainty_contingency"):
    if order is None:
        order = CERTAINTY_ORDER
    labels = order + sorted(
        k for k in set(list(table[True].keys()) + list(table[False].keys()))
        if k not in order
    )
    groups     = ["In OpenTargets", "Not in OpenTargets"]
    row_totals = [sum(table[True].values()), sum(table[False].values())]
    counts     = [[table[True][l], table[False][l]] for l in labels]
    pcts       = [
        [table[True][l]  / row_totals[0] * 100 if row_totals[0] else 0,
         table[False][l] / row_totals[1] * 100 if row_totals[1] else 0]
        for l in labels
    ]

    x      = np.arange(len(groups))
    width  = 0.22
    colors = ["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"{title} Label Distribution: In OpenTargets vs Not\n({stem})",
        fontsize=13, fontweight="bold"
    )

    for ax, (data, ylabel, title) in zip(axes, [
        (counts, "Sentence count",  "Absolute counts"),
        (pcts,   "Percentage (%)", "Relative (% within group)"),
    ]):
        for i, (label, vals) in enumerate(zip(labels, data)):
            offset = (i - len(labels) / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=label,
                          color=colors[i % len(colors)], alpha=0.85)
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h,
                            f"{h:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{g}\n(n={row_totals[i]:,})" for i, g in enumerate(groups)],
            fontsize=10
        )
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = f"results/{stem}_{suffix}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved to:    {out_path}")


# ----------------------------------------------
# Main
# ----------------------------------------------

def main():
    path = r"C:\Users\Nicol\OneDrive\Datalogi\10. Semester\Code\KG_uncertainty_thesis\Test framework\FINAL_relation_matchings_found\iKraph-OpenTargets\ikraph_drug_disease_opentargets_single_sentence_finalprob.json_enriched.json"
    print(f"\nLoading: {path}")
    data = load_data(path)
    print(f"Total entries in file:  {len(data):,}")

    mapped = filter_mapped(data)
    mapped = attach_certainty_stats(mapped)
    print(f"Entries with mapping_success=True: {len(mapped):,}")

    if not mapped:
        print("No mapped entries found. Exiting.")
        sys.exit(0)

    # Infer approved OT pair count from filename
    filename = Path(path).name
    total_positives, phase_label = (44831, "Phase 4_3_2")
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
    cmp_row("Mean of avg_final_certainty",         "avg_final_certainty")
    cmp_row("Mean of max_final_certainty",         "max_final_certainty")

    # -- 3. Certainty contingency table ------------------
    section("3. Certainty Label Contingency Table")
    ctable = certainty_contingency(mapped)
    print_contingency(ctable)

    # -- 4. Factuality contingency table -----------------
    section("4. Factuality Label Contingency Table")
    ftable = factuality_contingency(mapped)
    print_contingency(ftable, order=FACTUALITY_ORDER)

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
            ("Mean of avg_final_certainty","avg_final_certainty", ".4f"),
            ("Mean of max_final_certainty","max_final_certainty", ".4f"),
            ("Max  of max_final_certainty","max_final_cert_max",  ".4f"),
        ]:
            v1, v2 = ot[key], not_ot[key]
            v1s = f"{v1:{fmt}}" if not (isinstance(v1, float) and np.isnan(v1)) else "N/A"
            v2s = f"{v2:{fmt}}" if not (isinstance(v2, float) and np.isnan(v2)) else "N/A"
            print(f"  {label:<38} {v1s:>10}  {v2s:>10}")

        section("3. Certainty Label Contingency Table")
        print_contingency(ctable)

        section("4. Factuality Label Contingency Table")
        print_contingency(ftable, order=FACTUALITY_ORDER)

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
    plot_final_certainty(mapped, stem)
    plot_contingency(ctable, stem, title="Certainty", order=CERTAINTY_ORDER, suffix="certainty_contingency")
    plot_contingency(ftable, stem, title="Factuality", order=FACTUALITY_ORDER, suffix="factuality_contingency")

    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()