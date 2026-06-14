"""
print_distributions.py

Prints the factuality and polarity label distributions from the output of
annotate_factuality.py (the multitask model with Certain/Probable/Doubtful
and Positive/Negative labels).

Usage:
    python print_distributions.py \
        --input ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_factuality.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    input_path = "ikraph_drug_disease_opentargets_combined_annotated.json"
    with open(input_path, encoding="utf-8") as f:
        relations = json.load(f)

    fact_counter = Counter()
    pol_counter  = Counter()
    total = 0

    for relation in relations:
        for article in relation.get("articles", []):
            for ev in article.get("evidence_sentences") or []:
                if "factuality" not in ev:
                    continue
                fact_counter[ev["factuality"]] += 1
                pol_counter[ev["polarity"]]    += 1
                total += 1

    if total == 0:
        print("No annotated sentences found.")
        return

    print(f"Total annotated sentences: {total:,}\n")

    print("Factuality distribution")
    print("-" * 36)
    for label, count in fact_counter.most_common():
        bar = "█" * int(count / total * 40)
        print(f"  {label:<12} {count:>7,}  ({count / total * 100:5.1f}%)  {bar}")

    print()

    print("Polarity distribution")
    print("-" * 36)
    for label, count in pol_counter.most_common():
        bar = "█" * int(count / total * 40)
        print(f"  {label:<12} {count:>7,}  ({count / total * 100:5.1f}%)  {bar}")


if __name__ == "__main__":
    main()