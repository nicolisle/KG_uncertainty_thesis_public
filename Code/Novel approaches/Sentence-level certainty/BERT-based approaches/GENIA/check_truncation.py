"""
check_token_lengths.py — Check how often max_length truncation affects inputs.

Usage:
    python check_token_lengths.py --data genia_relations_clean.csv --max_length 256
"""

import argparse
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

MODEL_REGISTRY = {
    "bert":       "bert-base-uncased",
    "biobert":    "dmis-lab/biobert-v1.1",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}

# Auto-detect column names
COLUMN_SETS = {
    "genia":       {"entity1": "Cause",        "relation": "Relation_type", "entity2": "Theme",       "evidence": "clue_text"},
    "factuality":  {"entity1": "Subject_text",  "relation": "Relation_type", "entity2": "Object_text", "evidence": "Evidence_sentence"},
}


def detect_columns(df):
    if "Cause" in df.columns:
        return COLUMN_SETS["genia"]
    elif "Subject_text" in df.columns:
        return COLUMN_SETS["factuality"]
    else:
        raise ValueError(f"Unknown dataset format. Columns: {list(df.columns)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    cols = detect_columns(df)
    print(f"Loaded {len(df)} rows from {args.data}")
    print(f"Detected format: entity1={cols['entity1']}, entity2={cols['entity2']}")
    print(f"Max length: {args.max_length}")

    for model_name, model_path in MODEL_REGISTRY.items():
        print(f"\n{'=' * 60}")
        print(f"  {model_name.upper()} ({model_path})")
        print(f"{'=' * 60}")

        tokenizer = AutoTokenizer.from_pretrained(model_path)

        lengths = []
        truncated_examples = []

        for _, row in df.iterrows():
            e1  = str(row[cols["entity1"]]).strip()
            rel = str(row[cols["relation"]]).strip()
            e2  = str(row[cols["entity2"]]).strip()
            claim = f"Claim: {e1} {rel} {e2}"
            evidence = str(row[cols["evidence"]]).strip()

            # Tokenize WITHOUT truncation to get true length
            tokens = tokenizer(claim, evidence, truncation=False)
            length = len(tokens["input_ids"])
            lengths.append(length)

            if length > args.max_length and len(truncated_examples) < 3:
                truncated_examples.append({
                    "claim": claim[:80],
                    "evidence": evidence[:100],
                    "tokens": length,
                    "lost": length - args.max_length,
                })

        lengths = np.array(lengths)
        truncated = (lengths > args.max_length).sum()

        print(f"\n  Total samples:     {len(lengths)}")
        print(f"  Truncated (>{args.max_length}):  {truncated}  ({truncated / len(lengths) * 100:.1f}%)")
        print(f"  Not truncated:     {len(lengths) - truncated}  ({(len(lengths) - truncated) / len(lengths) * 100:.1f}%)")

        print(f"\n  Token length stats:")
        print(f"    Min:      {lengths.min()}")
        print(f"    Mean:     {lengths.mean():.0f}")
        print(f"    Median:   {np.median(lengths):.0f}")
        print(f"    Max:      {lengths.max()}")

        print(f"\n  Percentiles:")
        for p in [75, 90, 95, 99]:
            val = np.percentile(lengths, p)
            print(f"    {p}th:     {val:.0f}")

        # Histogram buckets
        print(f"\n  Length distribution:")
        buckets = [(0, 64), (64, 128), (128, 192), (192, 256), (256, 384), (384, 512), (512, float("inf"))]
        for lo, hi in buckets:
            count = ((lengths >= lo) & (lengths < hi)).sum()
            if count > 0:
                bar = "█" * int(count / len(lengths) * 40)
                hi_str = f"{int(hi)}" if hi != float("inf") else "∞"
                print(f"    {int(lo):>4}-{hi_str:<4}  {count:>6}  ({count / len(lengths) * 100:5.1f}%)  {bar}")

        # Show truncated examples
        if truncated_examples:
            print(f"\n  Example truncated samples:")
            for ex in truncated_examples:
                print(f"    [{ex['tokens']} tokens, {ex['lost']} lost]")
                print(f"      Claim:    {ex['claim']}...")
                print(f"      Evidence: {ex['evidence']}...")


if __name__ == "__main__":
    main()