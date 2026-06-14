"""
annotate_factuality.py

Runs the trained MultitaskBERTClassifier over all evidence sentences in the
evidence-annotated JSON produced by annotate_evidences_rule_based_ner.py and
writes a new JSON file where every evidence sentence is extended with:

    "factuality":        "Certain" | "Probable" | "Doubtful"
    "factuality_conf":   0.0–1.0   (confidence of top prediction)
    "factuality_scores": {"Certain": ..., "Probable": ..., "Doubtful": ...}
    "polarity":          "Positive" | "Negative"
    "polarity_conf":     0.0–1.0
    "polarity_scores":   {"Positive": ..., "Negative": ...}

Sentences where evidence_sentences is null or [] are left unchanged.

Usage:
    python annotate_factuality.py \
        --input   ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_evidence.json \
        --checkpoint checkpoints/pubmedbert_20260422/pubmedbert_epoch4.pt \
        --model   pubmedbert \
        --output  ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_factuality.json

Optional:
    --batch_size  N     inference batch size (default: 32)
    --config      path  path to config.json saved alongside the checkpoint;
                        if omitted the script looks in the checkpoint directory
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# factuality_classifier.py must be on the path
sys.path.insert(0, str(Path(__file__).parent))
from factuality_classifier import TrainingConfig, MultitaskTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_ner_config(checkpoint_path: str, model_arg: str, device: str) -> TrainingConfig:
    """Load TrainingConfig from a config.json next to the checkpoint, or use defaults."""
    config_path = Path(checkpoint_path).parent / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            saved = json.load(f)
        print(f"  Loaded config from {config_path}")
        return TrainingConfig(
            model_name = saved.get("model_name", model_arg),
            dropout    = saved.get("dropout", 0.2),
            device     = device,
        )
    print("  No config.json found — using defaults")
    return TrainingConfig(model_name=model_arg, device=device)


def build_samples(relations: list[dict]) -> list[tuple[int, int, int, dict]]:
    """
    Flatten every evidence sentence across all relations and articles into a
    list of (relation_idx, article_idx, sentence_idx, sample_dict) tuples.

    The sample_dict has the keys expected by MultitaskDataset / trainer.predict():
        entity1, relation, entity2, evidence
    Labels are not included — the dataset silently sets them to -1 for inference.
    """
    flat = []
    for r_idx, relation in enumerate(relations):
        entity1  = relation.get("drug_name",    "")
        entity2  = relation.get("disease_name", "")
        rel_type = relation.get("correlation",  "")   # e.g. "negative" / "positive"

        for a_idx, article in enumerate(relation.get("articles", [])):
            sentences = article.get("evidence_sentences")
            if not sentences:          # None (missing abstract) or [] (no match)
                continue
            for s_idx, ev in enumerate(sentences):
                sample = {
                    "entity1":  entity1,
                    "relation": rel_type,
                    "entity2":  entity2,
                    "evidence": ev["sentence"],
                }
                flat.append((r_idx, a_idx, s_idx, sample))
    return flat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Annotate evidence sentences with factuality and polarity predictions."
    )
    parser.add_argument("--input",      required=True,
                        help="Evidence-annotated JSON (output of annotate_evidences_rule_based_ner.py)")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to .pt model checkpoint")
    parser.add_argument("--model",      required=True,
                        choices=["bert", "biobert", "pubmedbert"],
                        help="Model variant matching the checkpoint")
    parser.add_argument("--output",     required=True,
                        help="Output JSON path")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--config",     default=None,
                        help="Explicit path to config.json (optional)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Load data ────────────────────────────────────────────────────────────
    print(f"\nLoading {args.input} …")
    with open(args.input, encoding="utf-8") as f:
        relations = json.load(f)
    print(f"  {len(relations):,} relations loaded")

    # ── Flatten all evidence sentences into a single list ───────────────────
    flat_index = build_samples(relations)
    total_sentences = len(flat_index)
    print(f"  {total_sentences:,} evidence sentences to annotate")

    if total_sentences == 0:
        print("No evidence sentences found — nothing to do. Writing unchanged output.")
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(relations, f, ensure_ascii=False, indent=2)
        return

    # ── Load model ───────────────────────────────────────────────────────────
    config_path = args.config or str(Path(args.checkpoint).parent / "config.json")
    print(f"\nLoading model [{args.model.upper()}] from {args.checkpoint} …")
    config  = load_ner_config(args.checkpoint, args.model, device)
    trainer = MultitaskTrainer(config)
    trainer.load(args.checkpoint)

    # ── Run inference in one pass ────────────────────────────────────────────
    # Override batch_size for inference without touching the config permanently
    original_bs = trainer.config.batch_size
    trainer.config.batch_size = args.batch_size

    print(f"\nRunning inference (batch_size={args.batch_size}) …")
    samples_only = [entry[3] for entry in flat_index]
    predictions  = trainer.predict(samples_only)

    trainer.config.batch_size = original_bs   # restore

    # ── Write predictions back into the relation tree ────────────────────────
    for (r_idx, a_idx, s_idx, _sample), pred in zip(flat_index, predictions):
        ev_sentence = relations[r_idx]["articles"][a_idx]["evidence_sentences"][s_idx]
        ev_sentence["factuality"]        = pred["factuality"]
        ev_sentence["factuality_conf"]   = pred["factuality_conf"]
        ev_sentence["factuality_scores"] = pred["factuality_scores"]
        ev_sentence["polarity"]          = pred["polarity"]
        ev_sentence["polarity_conf"]     = pred["polarity_conf"]
        ev_sentence["polarity_scores"]   = pred["polarity_scores"]

    # ── Save ─────────────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting output to {output_path} …")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(relations, f, ensure_ascii=False, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────────
    from collections import Counter
    fact_counts = Counter(p["factuality"] for p in predictions)
    pol_counts  = Counter(p["polarity"]   for p in predictions)

    print("\n=== Summary ===")
    print(f"  Relations            : {len(relations):>8,}")
    print(f"  Sentences annotated  : {total_sentences:>8,}")
    print(f"\n  Factuality distribution:")
    for label, count in fact_counts.most_common():
        print(f"    {label:<12} {count:>7,}  ({count / total_sentences * 100:.1f}%)")
    print(f"\n  Polarity distribution:")
    for label, count in pol_counts.most_common():
        print(f"    {label:<12} {count:>7,}  ({count / total_sentences * 100:.1f}%)")
    print(f"\n  Output written to {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()