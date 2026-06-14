import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

FACTUALITY_MATCHES = "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Test framework\\FINAL_relation_matchings_found\\iKraph-Factuality\\FINAL_MATCHES_FACTUALITY.json"
GENIA_MATCHES = "C:\\Users\\Nicol\\OneDrive\\Datalogi\\10. Semester\\Code\\KG_uncertainty_thesis\\Test framework\\FINAL_relation_matchings_found\\iKraph-GENIA\\FINAL_MATCHES_GENIA.json"


def get_matches(path):
    with open(path) as f:
        d = json.load(f)
    records = []
    for entry in d:
        records.append({
            "factuality_label": entry.get("factuality_label"),
            "ikraph_probability": entry.get("ikraph_probability"),
            "ikraph_score": entry.get("ikraph_score")
        })
    return pd.DataFrame(records)


FACTUALITY_ORDER = ["Fact", "Probable", "Possible", "Counterfact"]  # "Uncommitted" excluded
GENIA_ORDER = ["Certain", "Probable", "Doubtful"]


def _resolve_labels(groups, label_order):
    if label_order:
        labels = [l for l in label_order if l in groups.index]
        labels += [l for l in groups.index if l not in label_order]
    else:
        labels = groups.index.tolist()
    return labels


def _center_suptitle(fig, ax, text, fontsize=13):
    """Place a bold suptitle centered on the axes after tight_layout has run."""
    ax_pos = ax.get_position()
    ax_center_x = (ax_pos.x0 + ax_pos.x1) / 2
    fig.suptitle(text, fontsize=fontsize, fontweight="bold",
                 x=ax_center_x, y=0.98, ha="center")
    fig.subplots_adjust(top=0.90)


def _apply_common_style(fig, ax, subtitle, ylabel="iKraph Probability"):
    """Apply the shared figure/axis style: subtitle, axis labels, grid."""
    ax.set_title(subtitle, fontsize=11)

    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([i / 10 for i in range(0, 11)])
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=11)


def plot_probability_boxplots(df, subtitle, ax, fig, label_order=None):
    groups = df.groupby("factuality_label")["ikraph_probability"].apply(list)
    labels = _resolve_labels(groups, label_order)
    data = [groups[l] for l in labels]

    ax.boxplot(data, patch_artist=True,
               boxprops=dict(facecolor="steelblue", alpha=0.6),
               medianprops=dict(color="black", linewidth=2),
               whiskerprops=dict(color="black"),
               capprops=dict(color="black"),
               flierprops=dict(marker="o", markersize=3, alpha=0.5, markeredgewidth=0.8))

    # n counts and mean markers
    for i, (label, values) in enumerate(zip(labels, data), start=1):
        ax.text(i, 0.0, f"n={len(values)}", ha="center", fontsize=11, color="gray")
        ax.scatter(i, np.mean(values), marker="X", s=80,
                   color="white", edgecolors="black", linewidths=1.2, zorder=5)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=11)

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="X", color="w", markerfacecolor="white",
               markeredgecolor="black", markersize=10, label="Mean")
    ]
    ax.legend(handles=legend_handles, fontsize=11, loc="upper right")

    _apply_common_style(fig, ax, subtitle)


def plot_probability_stripplot(df, subtitle, ax, fig, label_order=None):
    groups = df.groupby("factuality_label")["ikraph_probability"].apply(list)
    labels = _resolve_labels(groups, label_order)

    colors = plt.cm.tab10.colors
    for i, label in enumerate(labels):
        values = np.array(groups[label])
        jitter = np.random.uniform(-0.02, 0.02, size=len(values))
        ax.scatter(i + jitter, values, alpha=0.5, s=15, color=colors[i % len(colors)])
        ax.hlines(np.median(values), i - 0.3, i + 0.3, colors="black", linewidth=2, zorder=5)
        ax.scatter(i, np.mean(values), marker="X", s=80,
                   color="white", edgecolors="black", linewidths=1.2, zorder=6)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)

    for i, label in enumerate(labels):
        ax.text(i, -0.01, f"n={len(groups[label])}", ha="center", fontsize=9, color="gray")

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="X", color="w", markerfacecolor="white",
               markeredgecolor="black", markersize=8, label="Mean")
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="upper right")

    _apply_common_style(fig, ax, subtitle)


if __name__ == "__main__":
    factuality_df = get_matches(FACTUALITY_MATCHES)
    genia_df = get_matches(GENIA_MATCHES)

    # Remove "Uncommitted" class from Factuality data
    factuality_df = factuality_df[factuality_df["factuality_label"] != "Uncommitted"]

    print("=== Factuality Matches ===")
    print(factuality_df.groupby("factuality_label")["ikraph_probability"].describe())
    print("\n=== GENIA Matches ===")
    print(genia_df.groupby("factuality_label")["ikraph_probability"].describe())

    # --- Factuality: Boxplot ---
    fig, ax = plt.subplots(figsize=(5, 6))
    plot_probability_boxplots(
        factuality_df,
        subtitle="iKraph Probability by Factuality Class",
        ax=ax, fig=fig, label_order=FACTUALITY_ORDER
    )
    plt.tight_layout()
    _center_suptitle(fig, ax, "Factuality Matches")
    plt.savefig("ikraph_probability_boxplots_factuality.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to ikraph_probability_boxplots_factuality.png")

    # --- GENIA: Boxplot ---
    fig, ax = plt.subplots(figsize=(5, 6))
    plot_probability_boxplots(
        genia_df,
        subtitle="iKraph Probability by Certainty Class",
        ax=ax, fig=fig, label_order=GENIA_ORDER
    )
    plt.tight_layout()
    _center_suptitle(fig, ax, "GENIA Matches")
    plt.savefig("ikraph_probability_boxplots_genia.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to ikraph_probability_boxplots_genia.png")

    # --- Factuality: Strip plot ---
    fig, ax = plt.subplots(figsize=(5, 6))
    plot_probability_stripplot(
        factuality_df,
        subtitle="iKraph Probability by Factuality Class",
        ax=ax, fig=fig, label_order=FACTUALITY_ORDER
    )
    plt.tight_layout()
    _center_suptitle(fig, ax, "Factuality Matches")
    plt.savefig("ikraph_probability_stripplots_factuality.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to ikraph_probability_stripplots_factuality.png")

    # --- GENIA: Strip plot ---
    fig, ax = plt.subplots(figsize=(5, 6))
    plot_probability_stripplot(
        genia_df,
        subtitle="iKraph Probability by Certainty Class",
        ax=ax, fig=fig, label_order=GENIA_ORDER
    )
    plt.tight_layout()
    _center_suptitle(fig, ax, "GENIA Matches")
    plt.savefig("ikraph_probability_stripplots_genia.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to ikraph_probability_stripplots_genia.png")