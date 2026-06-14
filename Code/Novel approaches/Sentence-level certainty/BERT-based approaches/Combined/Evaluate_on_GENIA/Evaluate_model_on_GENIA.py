"""
evaluate_on_GENIA.py — Evaluate a model trained on combined data against GENIA only.

Usage:
    python evaluate_on_GENIA.py \
        --checkpoint checkpoints/pubmedbert_20260422/pubmedbert_epoch4.pt \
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
    TrainingConfig, MultitaskTrainer, MultitaskDataset,
    FACT_LABEL2ID, FACT_ID2LABEL, NUM_FACT_LABELS,
    POL_LABEL2ID, POL_ID2LABEL, NUM_POL_LABELS,
)

RESULTS_DIR = "results"
FACT_LABELS = list(FACT_LABEL2ID.keys())   # ["Certain", "Probable", "Doubtful"]
POL_LABELS  = list(POL_LABEL2ID.keys())    # ["Positive", "Negative"]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")

    # Validate
    df = df[df["Factuality"].isin(FACT_LABEL2ID.keys())]
    df = df[df["Polarity"].isin(POL_LABEL2ID.keys())]

    print(f"\nFactuality distribution:")
    for label, count in df["Factuality"].value_counts().items():
        print(f"  {label:<12} {count:>6}  ({count / len(df) * 100:.1f}%)")

    print(f"\nPolarity distribution:")
    for label, count in df["Polarity"].value_counts().items():
        print(f"  {label:<12} {count:>6}  ({count / len(df) * 100:.1f}%)")

    return df.reset_index(drop=True)


def df_to_samples(df: pd.DataFrame) -> list[dict]:
    samples = []
    for _, row in df.iterrows():
        samples.append({
            "entity1":          str(row["Cause"]),
            "relation":         str(row["Relation_type"]),
            "entity2":          str(row["Theme"]),
            "evidence":         str(row["clue_text"]),
            "factuality_label": str(row["Factuality"]),
            "polarity_label":   str(row["Polarity"]),
        })
    return samples


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_full(trainer, samples, df, batch_size):
    dataset    = MultitaskDataset(samples, trainer.tokenizer, trainer.config.max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    trainer.model.eval()
    all_fact_preds, all_fact_labels, all_fact_probs = [], [], []
    all_pol_preds,  all_pol_labels,  all_pol_probs  = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(trainer.config.device) for k, v in batch.items()}
            fact_logits, pol_logits = trainer.model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
            )

            all_fact_preds.extend(fact_logits.argmax(-1).cpu().numpy())
            all_fact_labels.extend(batch["factuality_label"].cpu().numpy())
            all_fact_probs.extend(torch.softmax(fact_logits, -1).cpu().numpy())

            all_pol_preds.extend(pol_logits.argmax(-1).cpu().numpy())
            all_pol_labels.extend(batch["polarity_label"].cpu().numpy())
            all_pol_probs.extend(torch.softmax(pol_logits, -1).cpu().numpy())

    all_fact_preds  = np.array(all_fact_preds)
    all_fact_labels = np.array(all_fact_labels)
    all_fact_probs  = np.array(all_fact_probs)
    all_pol_preds   = np.array(all_pol_preds)
    all_pol_labels  = np.array(all_pol_labels)
    all_pol_probs   = np.array(all_pol_probs)

    def _compute_metrics(preds, labels, probs, label_names, label2id, id2label, num_labels):
        acc         = float(np.mean(preds == labels))
        macro_f1    = float(f1_score(labels, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))

        report_str = classification_report(
            labels, preds, labels=list(range(num_labels)),
            target_names=label_names, zero_division=0,
        )
        report_dict = classification_report(
            labels, preds, labels=list(range(num_labels)),
            target_names=label_names, zero_division=0, output_dict=True,
        )

        cm = confusion_matrix(labels, preds, labels=list(range(num_labels)))

        # Confidence analysis
        correct_mask = preds == labels
        pred_confs   = probs[np.arange(len(preds)), preds]
        avg_conf_correct   = float(np.mean(pred_confs[correct_mask])) if correct_mask.sum() > 0 else 0.0
        avg_conf_incorrect = float(np.mean(pred_confs[~correct_mask])) if (~correct_mask).sum() > 0 else 0.0

        return {
            "accuracy":     round(acc, 4),
            "macro_f1":     round(macro_f1, 4),
            "weighted_f1":  round(weighted_f1, 4),
            "report":       report_str,
            "report_dict":  report_dict,
            "confusion_matrix": cm.tolist(),
            "labels":       label_names,
            "confidence": {
                "avg_correct":   round(avg_conf_correct, 4),
                "avg_incorrect": round(avg_conf_incorrect, 4),
            },
        }

    fact_metrics = _compute_metrics(
        all_fact_preds, all_fact_labels, all_fact_probs,
        FACT_LABELS, FACT_LABEL2ID, FACT_ID2LABEL, NUM_FACT_LABELS,
    )
    pol_metrics = _compute_metrics(
        all_pol_preds, all_pol_labels, all_pol_probs,
        POL_LABELS, POL_LABEL2ID, POL_ID2LABEL, NUM_POL_LABELS,
    )

    return {
        "factuality":  fact_metrics,
        "polarity":    pol_metrics,
        "num_samples": len(all_fact_labels),
    }


def print_confusion_matrix(cm, labels, title):
    print(f"\n  {title}:")
    print(f"  {'':>12}  ", end="")
    for name in labels:
        print(f"{name:>10}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"  {labels[i]:>12}  ", end="")
        for val in row:
            print(f"{val:>10}", end="")
        print()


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

    trainer = MultitaskTrainer(config)
    trainer.load(args.checkpoint)

    # ---- Evaluate ----
    print(f"\nEvaluating on {len(samples)} GENIA samples...")
    metrics = evaluate_full(trainer, samples, df, args.batch_size)
    fm = metrics["factuality"]
    pm = metrics["polarity"]

    # ---- Print Factuality results ----
    print("\n" + "=" * 60)
    print("  FACTUALITY EVALUATION — Combined model → GENIA dataset")
    print("=" * 60)
    print(f"\n  Model:       {args.model}")
    print(f"  Checkpoint:  {args.checkpoint}")
    print(f"  Dataset:     {args.data}")
    print(f"  Samples:     {metrics['num_samples']}")

    print(f"\n  Accuracy:     {fm['accuracy']:.4f}")
    print(f"  Macro-F1:     {fm['macro_f1']:.4f}")
    print(f"  Weighted-F1:  {fm['weighted_f1']:.4f}")

    print(f"\n  Avg confidence (correct):   {fm['confidence']['avg_correct']:.4f}")
    print(f"  Avg confidence (incorrect): {fm['confidence']['avg_incorrect']:.4f}")

    print(f"\n{fm['report']}")

    print_confusion_matrix(fm["confusion_matrix"], FACT_LABELS, "Factuality Confusion Matrix")

    # ---- Print Polarity results ----
    print("\n" + "-" * 60)
    print("  POLARITY EVALUATION")
    print("-" * 60)

    print(f"\n  Accuracy:     {pm['accuracy']:.4f}")
    print(f"  Macro-F1:     {pm['macro_f1']:.4f}")
    print(f"  Weighted-F1:  {pm['weighted_f1']:.4f}")

    print(f"\n  Avg confidence (correct):   {pm['confidence']['avg_correct']:.4f}")
    print(f"  Avg confidence (incorrect): {pm['confidence']['avg_incorrect']:.4f}")

    print(f"\n{pm['report']}")

    print_confusion_matrix(pm["confusion_matrix"], POL_LABELS, "Polarity Confusion Matrix")

    # ---- Sample predictions ----
    print(f"\n{'=' * 60}")
    print("  Sample Predictions (first 10)")
    print("=" * 60)
    preds = trainer.predict(samples[:10])
    for i, p in enumerate(preds):
        true_fact = samples[i]["factuality_label"]
        true_pol  = samples[i]["polarity_label"]
        fact_ok = "✓" if p["factuality"] == true_fact else "✗"
        pol_ok  = "✓" if p["polarity"] == true_pol else "✗"
        print(f"\n  Claim    : {p['claim'][:80]}...")
        print(f"  Evidence : {p['evidence'][:100]}...")
        print(f"  [{fact_ok}] Fact: {p['factuality']} ({p['factuality_conf']:.3f})  |  True: {true_fact}")
        print(f"  [{pol_ok}] Pol:  {p['polarity']} ({p['polarity_conf']:.3f})  |  True: {true_pol}")

    # ---- Save results ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "timestamp":   timestamp,
        "model":       args.model,
        "checkpoint":  args.checkpoint,
        "dataset":     args.data,
        "num_samples": metrics["num_samples"],
        "factuality": {
            "accuracy":    fm["accuracy"],
            "macro_f1":    fm["macro_f1"],
            "weighted_f1": fm["weighted_f1"],
            "per_class": {
                label: {
                    "precision": round(fm["report_dict"][label]["precision"], 4),
                    "recall":    round(fm["report_dict"][label]["recall"], 4),
                    "f1":        round(fm["report_dict"][label]["f1-score"], 4),
                    "support":   fm["report_dict"][label]["support"],
                }
                for label in FACT_LABELS
            },
            "confusion_matrix": fm["confusion_matrix"],
            "confusion_labels": FACT_LABELS,
            "confidence":       fm["confidence"],
        },
        "polarity": {
            "accuracy":    pm["accuracy"],
            "macro_f1":    pm["macro_f1"],
            "weighted_f1": pm["weighted_f1"],
            "per_class": {
                label: {
                    "precision": round(pm["report_dict"][label]["precision"], 4),
                    "recall":    round(pm["report_dict"][label]["recall"], 4),
                    "f1":        round(pm["report_dict"][label]["f1-score"], 4),
                    "support":   pm["report_dict"][label]["support"],
                }
                for label in POL_LABELS
            },
            "confusion_matrix": pm["confusion_matrix"],
            "confusion_labels": POL_LABELS,
            "confidence":       pm["confidence"],
        },
    }

    result_path = os.path.join(RESULTS_DIR, f"eval_genia_{args.model}_{timestamp}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {result_path}")


if __name__ == "__main__":
    main()