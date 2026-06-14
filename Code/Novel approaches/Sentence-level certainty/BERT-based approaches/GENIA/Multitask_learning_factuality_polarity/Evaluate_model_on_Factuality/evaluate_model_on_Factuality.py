"""
evaluate_external.py — Evaluate a trained multitask model on an external dataset.

Usage:
    python evaluate_external.py \
        --checkpoint checkpoints/pubmedbert_20260420_143022/pubmedbert_epoch4.pt \
        --model pubmedbert \
        --data factuality_relations_clean.csv

Since the external dataset has no polarity column, only the factuality head is evaluated.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_recall_fscore_support, ConfusionMatrixDisplay,
)
from torch.utils.data import DataLoader

from factuality_classifier import (
    TrainingConfig, MultitaskTrainer, MultitaskDataset,
    FACT_LABEL2ID, FACT_ID2LABEL, NUM_FACT_LABELS,
)

RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_and_prepare(path: str) -> pd.DataFrame:
    """Load cleaned external CSV and validate."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")

    # Validate factuality labels
    valid = set(FACT_LABEL2ID.keys())
    invalid = df[~df["Factuality"].isin(valid)]
    if len(invalid) > 0:
        print(f"  WARNING: {len(invalid)} rows with unmapped Factuality labels dropped")
        print(f"  Values: {invalid['Factuality'].value_counts().to_dict()}")
        df = df[df["Factuality"].isin(valid)]

    print(f"\nFactuality distribution:")
    for label, count in df["Factuality"].value_counts().items():
        print(f"  {label:<12} {count:>6}  ({count / len(df) * 100:.1f}%)")

    # Show original label breakdown if column exists
    if "Factuality_original" in df.columns:
        print(f"\nOriginal label breakdown:")
        cross = df.groupby(["Factuality_original", "Factuality"]).size()
        for (orig, mapped), count in cross.items():
            print(f"  {orig:<14} → {mapped:<12} {count:>6}")

    return df.reset_index(drop=True)


def df_to_samples(df: pd.DataFrame) -> list[dict]:
    """Convert external dataset rows to model input format."""
    samples = []
    for _, row in df.iterrows():
        samples.append({
            "entity1":          str(row["Subject_text"]),
            "relation":         str(row["Correlation_type"]),
            "entity2":          str(row["Object_text"]),
            "evidence":         str(row["Evidence_sentence"]),
            "factuality_label": str(row["Factuality"]),
            "polarity_label":   "Positive",    # dummy — no polarity in this dataset
        })
    return samples


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_factuality(trainer, samples, df, batch_size):
    """Run factuality-only evaluation with detailed metrics."""
    dataset    = MultitaskDataset(samples, trainer.tokenizer, trainer.config.max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    # Collect predictions
    trainer.model.eval()
    all_preds, all_labels = [], []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(trainer.config.device) for k, v in batch.items()}
            fact_logits, _ = trainer.model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
            )
            probs = torch.softmax(fact_logits, dim=-1).cpu().numpy()
            preds = fact_logits.argmax(-1).cpu().numpy()
            labels = batch["factuality_label"].cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    target_names = [FACT_ID2LABEL[i] for i in range(NUM_FACT_LABELS)]

    # --- Overall metrics ---
    accuracy = float(np.mean(all_preds == all_labels))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))

    report_str = classification_report(
        all_labels, all_preds,
        labels=list(range(NUM_FACT_LABELS)),
        target_names=target_names,
        zero_division=0,
    )
    report_dict = classification_report(
        all_labels, all_preds,
        labels=list(range(NUM_FACT_LABELS)),
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    # --- Confusion matrix ---
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_FACT_LABELS)))

    # --- Per-original-label breakdown (if available) ---
    original_breakdown = None
    if "Factuality_original" in df.columns:
        original_breakdown = {}
        for orig_label in sorted(df["Factuality_original"].unique()):
            mask = df["Factuality_original"].values == orig_label
            if mask.sum() == 0:
                continue
            orig_preds  = all_preds[mask]
            orig_labels = all_labels[mask]
            orig_acc    = float(np.mean(orig_preds == orig_labels))
            orig_f1     = float(f1_score(orig_labels, orig_preds,
                                         average="macro", zero_division=0))
            # Prediction distribution for this original label
            pred_dist = {}
            for i in range(NUM_FACT_LABELS):
                count = int((orig_preds == i).sum())
                if count > 0:
                    pred_dist[FACT_ID2LABEL[i]] = count

            original_breakdown[orig_label] = {
                "count":    int(mask.sum()),
                "mapped_to": df[mask]["Factuality"].iloc[0],
                "accuracy": round(orig_acc, 4),
                "predictions": pred_dist,
            }

    # --- Confidence analysis ---
    correct_mask = all_preds == all_labels
    avg_conf_correct   = float(np.mean(all_probs[np.arange(len(all_preds)), all_preds][correct_mask]))
    avg_conf_incorrect = float(np.mean(all_probs[np.arange(len(all_preds)), all_preds][~correct_mask])) \
                         if (~correct_mask).sum() > 0 else 0.0

    return {
        "accuracy":          round(accuracy, 4),
        "macro_f1":          round(macro_f1, 4),
        "weighted_f1":       round(weighted_f1, 4),
        "report":            report_str,
        "report_dict":       report_dict,
        "confusion_matrix":  cm.tolist(),
        "confusion_labels":  target_names,
        "original_breakdown": original_breakdown,
        "confidence": {
            "avg_correct":   round(avg_conf_correct, 4),
            "avg_incorrect": round(avg_conf_incorrect, 4),
        },
        "num_samples":       len(all_labels),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .pt checkpoint file")
    parser.add_argument("--model",
                        choices=["bert", "biobert", "pubmedbert"],
                        required=True,
                        help="Model architecture (must match checkpoint)")
    parser.add_argument("--data", type=str, default="factuality_relations_clean_mapped.csv",
                        help="Path to cleaned external CSV")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load data ----
    df = load_and_prepare(args.data)
    samples = df_to_samples(df)

    # ---- Load model ----
    print(f"\nLoading model [{args.model.upper()}] from {args.checkpoint}")

    # Try to load config from checkpoint directory
    ckpt_dir = os.path.dirname(args.checkpoint)
    config_path = os.path.join(ckpt_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            saved_config = json.load(f)
        print(f"  Loaded config from {config_path}")
        config = TrainingConfig(
            model_name = saved_config.get("model_name", args.model),
            dropout    = saved_config.get("dropout", 0.2),
            device     = device,
        )
    else:
        print(f"  No config.json found, using defaults")
        config = TrainingConfig(model_name=args.model, device=device)

    trainer = MultitaskTrainer(config)
    trainer.load(args.checkpoint)

    # ---- Evaluate ----
    print(f"\nEvaluating on {len(samples)} samples...")
    metrics = evaluate_factuality(trainer, samples, df, args.batch_size)

    # ---- Print results ----
    print("\n" + "=" * 60)
    print("  FACTUALITY EVALUATION — External Dataset")
    print("=" * 60)
    print(f"\n  Model:       {args.model}")
    print(f"  Checkpoint:  {args.checkpoint}")
    print(f"  Dataset:     {args.data}")
    print(f"  Samples:     {metrics['num_samples']}")

    print(f"\n  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  Macro-F1:     {metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1:  {metrics['weighted_f1']:.4f}")

    print(f"\n  Avg confidence (correct):   {metrics['confidence']['avg_correct']:.4f}")
    print(f"  Avg confidence (incorrect): {metrics['confidence']['avg_incorrect']:.4f}")

    print(f"\n{metrics['report']}")

    # Confusion matrix
    print("  Confusion Matrix:")
    print(f"  {'':>12}  ", end="")
    for name in metrics["confusion_labels"]:
        print(f"{name:>10}", end="")
    print()
    for i, row in enumerate(metrics["confusion_matrix"]):
        print(f"  {metrics['confusion_labels'][i]:>12}  ", end="")
        for val in row:
            print(f"{val:>10}", end="")
        print()

    # Per-original-label breakdown
    if metrics["original_breakdown"]:
        print(f"\n  Per-Original-Label Breakdown:")
        print(f"  {'Original':<14} {'→ Mapped':<12} {'Count':>6} {'Acc':>8}  Predictions")
        print(f"  {'-'*80}")
        for orig, info in sorted(metrics["original_breakdown"].items()):
            pred_str = ", ".join(f"{k}={v}" for k, v in sorted(info["predictions"].items()))
            print(f"  {orig:<14} {info['mapped_to']:<12} {info['count']:>6} "
                  f"{info['accuracy']:>8.4f}  {pred_str}")

    # ---- Sample predictions ----
    print(f"\n{'=' * 60}")
    print("  Sample Predictions (first 10)")
    print("=" * 60)
    preds = trainer.predict(samples[:10])
    for i, p in enumerate(preds):
        true_label = samples[i]["factuality_label"]
        correct = "✓" if p["factuality"] == true_label else "✗"
        print(f"\n  [{correct}] Claim: {p['claim'][:80]}...")
        print(f"      Evidence: {p['evidence'][:100]}...")
        print(f"      Pred: {p['factuality']} ({p['factuality_conf']:.3f})  |  True: {true_label}")

    # ---- Save results ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "timestamp":    timestamp,
        "model":        args.model,
        "checkpoint":   args.checkpoint,
        "dataset":      args.data,
        "metrics":      {
            "accuracy":    metrics["accuracy"],
            "macro_f1":    metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "per_class": {
                label: {
                    "precision": round(metrics["report_dict"][label]["precision"], 4),
                    "recall":    round(metrics["report_dict"][label]["recall"], 4),
                    "f1":        round(metrics["report_dict"][label]["f1-score"], 4),
                    "support":   metrics["report_dict"][label]["support"],
                }
                for label in FACT_LABEL2ID.keys()
            },
        },
        "confusion_matrix":    metrics["confusion_matrix"],
        "confusion_labels":    metrics["confusion_labels"],
        "original_breakdown":  metrics["original_breakdown"],
        "confidence":          metrics["confidence"],
    }

    result_path = os.path.join(RESULTS_DIR, f"eval_external_{args.model}_{timestamp}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {result_path}")


if __name__ == "__main__":
    main()