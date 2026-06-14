"""
annotate_factuality_5class.py

Runs the trained BERTFactualityClassifier (5-class single-task model) over all
evidence sentences in the evidence-annotated JSON and writes a new JSON file
where every evidence sentence is extended with:

    "factuality_label":   "Fact" | "Probable" | "Possible" | "Uncommitted" | "Counterfact"
    "factuality_conf":    0.0–1.0   (confidence of top prediction)
    "factuality_scores":  {"Fact": ..., "Probable": ..., "Possible": ...,
                           "Uncommitted": ..., "Counterfact": ...}

Sentences where evidence_sentences is null or [] are left unchanged.

Usage:
    python annotate_factuality_5class.py \
        --input      ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_evidence.json \
        --checkpoint checkpoints/pubmedbert_epoch4.pt \
        --model      pubmedbert \
        --output     ikraph_drug_disease_opentargets_MAXPHASE(4_3_2)_factuality5.json

Optional:
    --batch_size  N     inference batch size (default: 32)
    --config      path  explicit path to config.json; if omitted the script
                        looks in the same directory as the checkpoint
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from factuality_classifier import (
    TrainingConfig, FactualityTrainer, FactualityDataset,
    LABEL2ID, ID2LABEL, NUM_LABELS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(checkpoint_path: str, model_arg: str, device: str) -> TrainingConfig:
    config_path = Path(checkpoint_path).parent / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            saved = json.load(f)
        print(f"  Loaded config from {config_path}")
        return TrainingConfig(
            model_name = saved.get("model_name", model_arg),
            dropout    = saved.get("dropout", 0.0),
            device     = device,
        )
    print("  No config.json found — using defaults")
    return TrainingConfig(model_name=model_arg, device=device)


def build_samples(relations: list[dict]) -> list[tuple[int, int, int, dict]]:
    """
    Flatten every evidence sentence into a list of
    (relation_idx, article_idx, sentence_idx, sample_dict) tuples.

    sample_dict keys expected by FactualityDataset / trainer.predict():
        entity1, relation, entity2, evidence
    No label is needed for inference — the dataset silently sets it to -1.
    """
    flat = []
    for r_idx, relation in enumerate(relations):
        entity1  = relation.get("drug_name",    "")
        entity2  = relation.get("disease_name", "")
        rel_type = relation.get("correlation",  "")

        for a_idx, article in enumerate(relation.get("articles", [])):
            sentences = article.get("evidence_sentences")
            if not sentences:
                continue
            for s_idx, ev in enumerate(sentences):
                flat.append((r_idx, a_idx, s_idx, {
                    "entity1":  entity1,
                    "relation": rel_type,
                    "entity2":  entity2,
                    "evidence": ev["sentence"],
                }))
    return flat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Annotate evidence sentences with 5-class factuality predictions."
    )
    parser.add_argument("--input",      required=True,
                        help="Evidence-annotated JSON")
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

    # ── Flatten evidence sentences ───────────────────────────────────────────
    flat_index = build_samples(relations)
    total_sentences = len(flat_index)
    print(f"  {total_sentences:,} evidence sentences to annotate")

    if total_sentences == 0:
        print("No evidence sentences found — nothing to do. Writing unchanged output.")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(relations, f, ensure_ascii=False, indent=2)
        return

    # ── Load model ───────────────────────────────────────────────────────────
    print(f"\nLoading model [{args.model.upper()}] from {args.checkpoint} …")
    config  = load_config(args.checkpoint, args.model, device)
    trainer = FactualityTrainer(config)
    trainer.load(args.checkpoint)

    # ── Run inference ────────────────────────────────────────────────────────
    print(f"\nRunning inference (batch_size={args.batch_size}) …")
    samples_only = [entry[3] for entry in flat_index]

    dataset    = FactualityDataset(samples_only, trainer.tokenizer, config.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_probs = []
    trainer.model.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting", unit="batch",
                          total=len(dataloader)):
            batch  = {k: v.to(device) for k, v in batch.items()}
            logits = trainer.model(batch["input_ids"],
                                   batch["attention_mask"],
                                   batch["token_type_ids"])
            all_probs.extend(torch.softmax(logits, dim=-1).cpu().numpy())

    predictions = []
    for sample, probs in zip(samples_only, all_probs):
        pred_id = int(np.argmax(probs))
        predictions.append({
            "label":      ID2LABEL[pred_id],
            "confidence": float(probs[pred_id]),
            "scores":     {ID2LABEL[i]: float(probs[i]) for i in range(NUM_LABELS)},
        })

    # ── Write predictions back into the relation tree ────────────────────────
    for (r_idx, a_idx, s_idx, _), pred in zip(flat_index, predictions):
        ev = relations[r_idx]["articles"][a_idx]["evidence_sentences"][s_idx]
        ev["factuality_label"]   = pred["label"]
        ev["factuality_conf"]    = round(pred["confidence"], 4)
        ev["factuality_scores"]  = {k: round(v, 4) for k, v in pred["scores"].items()}

    # ── Save ─────────────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting output to {output_path} …")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(relations, f, ensure_ascii=False, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────────
    label_counts = Counter(p["label"] for p in predictions)

    print("\n=== Summary ===")
    print(f"  Relations            : {len(relations):>8,}")
    print(f"  Sentences annotated  : {total_sentences:>8,}")
    print(f"\n  Factuality distribution:")
    for label in LABEL2ID:          # print in defined label order
        count = label_counts.get(label, 0)
        print(f"    {label:<14} {count:>7,}  ({count / total_sentences * 100:.1f}%)")
    print(f"\n  Output written to {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()