"""
evaluate_model_on_GENIA.py — Evaluate a model trained on the Factuality dataset
(5-class: Fact/Probable/Possible/Doubtful/Uncommitted) against the GENIA dataset
(3-class: Certain/Probable/Doubtful).

Prediction mapping (model output → GENIA label):
    Fact        → Certain
    Probable    → Probable
    Possible    → Probable
    Doubtful    → Doubtful
    Uncommitted → Doubtful

Usage:
    python evaluate_model_on_GENIA.py \
        --checkpoint checkpoints/pubmedbert_20260421/pubmedbert_epoch4.pt \
        --model pubmedbert \
        --data genia_relations_clean.csv
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from factuality_classifier import (
    TrainingConfig, FactualityTrainer, FactualityDataset,
    LABEL2ID, ID2LABEL, NUM_LABELS,
)

RESULTS_DIR = "results"

# Mapping: model's 5-class predictions → GENIA's 3-class scheme
# Model labels: Fact, Probable, Possible, Uncommitted, Counterfact
PRED_TO_GENIA = {
    "Fact":        "Certain",
    "Counterfact": "Certain",
    "Probable":    "Probable",
    "Possible":    "Doubtful",
    "Uncommitted": "Doubtful",
}

GENIA_LABELS = ["Certain", "Probable", "Doubtful"]
GENIA_LABEL2ID = {"Certain": 0, "Probable": 1, "Doubtful": 2}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_and_prepare(path: str) -> pd.DataFrame:
    """Load cleaned GENIA CSV and validate."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")

    valid = set(GENIA_LABELS)
    invalid = df[~df["Factuality"].isin(valid)]
    if len(invalid) > 0:
        print(f"  WARNING: {len(invalid)} rows with invalid Factuality labels dropped")
        df = df[df["Factuality"].isin(valid)]

    print(f"\nGENIA Factuality distribution:")
    for label, count in df["Factuality"].value_counts().items():
        print(f"  {label:<12} {count:>6}  ({count / len(df) * 100:.1f}%)")

    return df.reset_index(drop=True)


def df_to_samples(df: pd.DataFrame) -> list[dict]:
    """Convert GENIA rows to model input format.

    The model expects entity1/relation/entity2/evidence/label.
    We set label to the 5-class scheme's closest match so the dataset
    can tokenize, but we won't use it for evaluation — we compare
    mapped predictions against the original GENIA labels instead.
    """
    samples = []
    for _, row in df.iterrows():
        samples.append({
            "entity1":  str(row["Cause"]),
            "relation": str(row["Relation_type"]),
            "entity2":  str(row["Theme"]),
            "evidence": str(row["clue_text"]),
            "label":    "Fact",   # dummy — needed for tokenization, not used for eval
        })
    return samples


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_mapped(trainer, samples, true_labels_genia, batch_size):
    """
    Run model predictions (5-class), map to GENIA's 3-class scheme,
    and evaluate against ground truth.
    """
    dataset    = FactualityDataset(samples, trainer.tokenizer, trainer.config.max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    trainer.model.eval()
    all_raw_preds = []       # 5-class predicted label strings
    all_probs     = []

    with torch.no_grad():
        for batch in dataloader:
            batch  = {k: v.to(trainer.config.device) for k, v in batch.items()}
            logits = trainer.model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
            )
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = logits.argmax(-1).cpu().numpy()

            all_raw_preds.extend([ID2LABEL[p] for p in preds])
            all_probs.extend(probs)

    all_probs = np.array(all_probs)

    # Map predictions to GENIA's 3-class scheme
    mapped_preds = [PRED_TO_GENIA[p] for p in all_raw_preds]

    # Convert to numeric for sklearn
    true_ids = np.array([GENIA_LABEL2ID[l] for l in true_labels_genia])
    pred_ids = np.array([GENIA_LABEL2ID[l] for l in mapped_preds])

    # --- Metrics on mapped predictions ---
    accuracy    = float(np.mean(pred_ids == true_ids))
    macro_f1    = float(f1_score(true_ids, pred_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(true_ids, pred_ids, average="weighted", zero_division=0))

    report_str = classification_report(
        true_ids, pred_ids,
        labels=[0, 1, 2],
        target_names=GENIA_LABELS,
        zero_division=0,
    )
    report_dict = classification_report(
        true_ids, pred_ids,
        labels=[0, 1, 2],
        target_names=GENIA_LABELS,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(true_ids, pred_ids, labels=[0, 1, 2])

    # --- How often each raw 5-class prediction was made ---
    raw_pred_dist = {}
    for p in all_raw_preds:
        raw_pred_dist[p] = raw_pred_dist.get(p, 0) + 1

    # --- Per-GENIA-class: what raw predictions mapped to it ---
    mapping_breakdown = {}
    for genia_label in GENIA_LABELS:
        # Which raw labels map to this genia label
        sources = [k for k, v in PRED_TO_GENIA.items() if v == genia_label]
        counts = {s: sum(1 for r, m in zip(all_raw_preds, mapped_preds)
                         if r == s and m == genia_label) for s in sources}
        counts = {k: v for k, v in counts.items() if v > 0}
        mapping_breakdown[genia_label] = counts

    # --- Confidence analysis ---
    correct_mask = pred_ids == true_ids
    pred_confs   = all_probs[np.arange(len(all_raw_preds)),
                             [LABEL2ID[p] for p in all_raw_preds]]
    avg_conf_correct   = float(np.mean(pred_confs[correct_mask])) if correct_mask.sum() > 0 else 0.0
    avg_conf_incorrect = float(np.mean(pred_confs[~correct_mask])) if (~correct_mask).sum() > 0 else 0.0

    return {
        "accuracy":           round(accuracy, 4),
        "macro_f1":           round(macro_f1, 4),
        "weighted_f1":        round(weighted_f1, 4),
        "report":             report_str,
        "report_dict":        report_dict,
        "confusion_matrix":   cm.tolist(),
        "confusion_labels":   GENIA_LABELS,
        "raw_pred_dist":      raw_pred_dist,
        "mapping_breakdown":  mapping_breakdown,
        "confidence": {
            "avg_correct":    round(avg_conf_correct, 4),
            "avg_incorrect":  round(avg_conf_incorrect, 4),
        },
        "num_samples":        len(true_labels_genia),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model",
                        choices=["bert", "biobert", "pubmedbert"],
                        required=True)
    parser.add_argument("--data", type=str, default="genia_relations_clean.csv")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load GENIA data ----
    df = load_and_prepare(args.data)
    samples = df_to_samples(df)
    true_labels = df["Factuality"].tolist()

    # ---- Load model ----
    print(f"\nLoading model [{args.model.upper()}] from {args.checkpoint}")

    ckpt_dir    = os.path.dirname(args.checkpoint)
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

    trainer = FactualityTrainer(config)
    trainer.load(args.checkpoint)

    # ---- Evaluate ----
    print(f"\nEvaluating on {len(samples)} GENIA samples...")
    print(f"Mapping: {PRED_TO_GENIA}")
    metrics = evaluate_mapped(trainer, samples, true_labels, args.batch_size)

    # ---- Print results ----
    print("\n" + "=" * 60)
    print("  FACTUALITY EVALUATION — Factuality model → GENIA dataset")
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

    # Confusion matrix (3-class, after mapping)
    print("  Confusion Matrix (mapped predictions):")
    print(f"  {'':>12}  ", end="")
    for name in GENIA_LABELS:
        print(f"{name:>10}", end="")
    print()
    for i, row in enumerate(metrics["confusion_matrix"]):
        print(f"  {GENIA_LABELS[i]:>12}  ", end="")
        for val in row:
            print(f"{val:>10}", end="")
        print()

    # Raw 5-class prediction distribution
    print(f"\n  Raw prediction distribution (before mapping):")
    for label, count in sorted(metrics["raw_pred_dist"].items(),
                                key=lambda x: -x[1]):
        mapped = PRED_TO_GENIA[label]
        print(f"    {label:<14} → {mapped:<10} {count:>6}")

    # Mapping breakdown per GENIA class
    print(f"\n  Mapping breakdown (which raw preds → each GENIA class):")
    for genia_label, sources in metrics["mapping_breakdown"].items():
        if sources:
            src_str = ", ".join(f"{k}={v}" for k, v in sources.items())
            print(f"    {genia_label:<12} ← {src_str}")

    # ---- Sample predictions ----
    print(f"\n{'=' * 60}")
    print("  Sample Predictions (first 10)")
    print("=" * 60)
    preds = trainer.predict(samples[:10])
    for i, p in enumerate(preds):
        true_label  = true_labels[i]
        raw_pred    = p["label"]
        mapped_pred = PRED_TO_GENIA[raw_pred]
        correct     = "✓" if mapped_pred == true_label else "✗"
        print(f"\n  [{correct}] Claim: {p['claim'][:80]}...")
        print(f"      Evidence: {p['evidence'][:100]}...")
        print(f"      Raw pred: {raw_pred} → Mapped: {mapped_pred} ({p['confidence']:.3f})  |  True: {true_label}")

    # ---- Save results ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "timestamp":          timestamp,
        "model":              args.model,
        "checkpoint":         args.checkpoint,
        "dataset":            args.data,
        "prediction_mapping": PRED_TO_GENIA,
        "metrics": {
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
                for label in GENIA_LABELS
            },
        },
        "confusion_matrix":   metrics["confusion_matrix"],
        "confusion_labels":   GENIA_LABELS,
        "raw_pred_dist":      metrics["raw_pred_dist"],
        "mapping_breakdown":  metrics["mapping_breakdown"],
        "confidence":         metrics["confidence"],
    }

    result_path = os.path.join(RESULTS_DIR, f"eval_genia_{args.model}_{timestamp}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {result_path}")


if __name__ == "__main__":
    main()
