import json
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

OPEN_TARGETS_PATH = r"C:\Users\Nicol\OneDrive\Datalogi\10. Semester\Code\KG_uncertainty_thesis\Test framework\iKraph_matching\OpenTargets\results\ikraph_drug_disease_opentargets.json"
with open(OPEN_TARGETS_PATH, "r") as f:
    data = json.load(f)

# Apply filter to only keep entries with mapping_success = True
filtered_data = [entry for entry in data if entry.get("mapping_success")]

THRESHOLD = 500

relations_above_threshold = [entry for entry in filtered_data if entry.get("article_count", 0) > THRESHOLD]
print(f"Relations with >{THRESHOLD} supporting articles: {len(relations_above_threshold)}")

relations_above_threshold_and_in_OpenTargets = [entry for entry in relations_above_threshold if entry.get("in_opentargets", False)]
print(f"Relations with >{THRESHOLD} supporting articles and in OpenTargets: {len(relations_above_threshold_and_in_OpenTargets)}")

relations_above_threshold_and_not_in_OpenTargets = [entry for entry in relations_above_threshold if not entry.get("in_opentargets", False)]
print(f"Relations with >{THRESHOLD} supporting articles and NOT in OpenTargets: {len(relations_above_threshold_and_not_in_OpenTargets)}")

relations_below_threshold = [entry for entry in filtered_data if entry.get("article_count", 0) <= THRESHOLD]
print(f"Relations with <= {THRESHOLD} supporting articles: {len(relations_below_threshold)}")

relations_below_threshold_and_in_OpenTargets = [entry for entry in relations_below_threshold if entry.get("in_opentargets", False)]
print(f"Relations with <= {THRESHOLD} supporting articles and in OpenTargets: {len(relations_below_threshold_and_in_OpenTargets)}")

quit()

for entry in relations_above_threshold_and_not_in_OpenTargets:
    drug = entry.get("drug_name", "?")
    disease = entry.get("disease_name", "?")
    article_count = entry.get("article_count", 0)
    print(f"Relation NOT in OpenTargets: {drug} - {disease} (articles: {article_count})")

relations_below_threshold = [entry for entry in filtered_data if entry.get("article_count", 0) <= THRESHOLD]
print(f"Relations with <= {THRESHOLD} supporting articles: {len(relations_below_threshold)}")


# Count total number of articles of the filtered data
total_articles = sum((entry.get("article_count", 0)) for entry in relations_below_threshold)
print(f"Total # articles for relations below threshold: {total_articles}")
quit()
# Distribution of article counts across relations
article_counts = [entry.get("article_count", 0) for entry in filtered_data]
distribution = Counter(article_counts)

print(f"\nDistribution of supporting articles per relation:")
print(f"{'# Articles':<12} {'# Relations':<12} {'% of Relations'}")
print("-" * 40)
for count in sorted(distribution.keys()):
    num_relations = distribution[count]
    pct = num_relations / len(filtered_data) * 100
    print(f"{count:<12} {num_relations:<12} {pct:.1f}%")

# --- Visualization ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Distribution of Supporting Articles per Relation", fontsize=14, fontweight="bold")

sorted_counts = sorted(distribution.keys())
sorted_freqs = [distribution[k] for k in sorted_counts]
pcts = [f / len(filtered_data) * 100 for f in sorted_freqs]

# Left: Bar chart (full distribution)
axes[0].bar(sorted_counts, sorted_freqs, color="steelblue", edgecolor="white", linewidth=0.5)
axes[0].set_title("Full Distribution (Bar Chart)")
axes[0].set_xlabel("Number of Supporting Articles")
axes[0].set_ylabel("Number of Relations")
axes[0].yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

# Annotate bars with % if there aren't too many unique values
if len(sorted_counts) <= 20:
    for x, y, p in zip(sorted_counts, sorted_freqs, pcts):
        axes[0].text(x, y + max(sorted_freqs) * 0.01, f"{p:.1f}%",
                     ha="center", va="bottom", fontsize=8, color="dimgray")

# Right: Log-scale version to handle skewed distributions
axes[1].bar(sorted_counts, sorted_freqs, color="darkorange", edgecolor="white", linewidth=0.5)
axes[1].set_yscale("log")
axes[1].set_title("Log-Scale (handles skewed distributions)")
axes[1].set_xlabel("Number of Supporting Articles")
axes[1].set_ylabel("Number of Relations (log scale)")

plt.tight_layout()
plt.savefig("article_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as article_distribution.png")