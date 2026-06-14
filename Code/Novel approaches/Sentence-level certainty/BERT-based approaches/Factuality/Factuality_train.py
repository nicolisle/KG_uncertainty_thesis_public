import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import argparse
import json
import csv
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from factuality_classifier import (
    TrainingConfig, FactualityTrainer, FactualityDataset, LABEL2ID
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FACTUALITY_CSV_PATH = "factuality_relations_clean.csv"
VALID_LABELS = set(LABEL2ID.keys())   # {"Fact", "Probable", "Possible", "Uncommitted"}
RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_factuality_csv(path: str) -> pd.DataFrame:
    """Load the cleaned GENIA relations CSV."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    return df


def df_to_samples(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows into the dict format expected by FactualityDataset."""
    samples = []
    for _, row in df.iterrows():
        samples.append({
            "entity1":  str(row["Subject_text"]),
            "relation": str(row["Correlation_type"]),
            "entity2":  str(row["Object_text"]),
            "evidence": str(row["Evidence_sentence"]),
            "label":    str(row["Factuality"]),
        })
    return samples


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and filter the raw DataFrame."""
    initial = len(df)

    required = ["Factuality", "Evidence_sentence", "Subject_text", "Object_text", "Correlation_type"]
    df = df.dropna(subset=required)
    after_na = len(df)

    df = df[df["Factuality"].isin(VALID_LABELS)]
    after_labels = len(df)

    df["Evidence_sentence"] = df["Evidence_sentence"].str.strip()
    df["Subject_text"]     = df["Subject_text"].str.strip()
    df["Object_text"]     = df["Object_text"].str.strip()

    print(f"\nPreprocessing:")
    print(f"  Dropped NaN:              {initial - after_na}")
    print(f"  Dropped invalid labels:   {after_na - after_labels}")
    print(f"  Final:                    {initial} → {len(df)} samples")
    print(f"\nFactuality distribution:")
    print(df["Factuality"].value_counts().to_string())
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame,
               val_size: float  = 0.15,
               test_size: float = 0.15,
               seed: int        = 42):
    """Stratified train / val / test split."""
    train_val, test = train_test_split(
        df, test_size=test_size,
        stratify=df["Factuality"], random_state=seed
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val,
        stratify=train_val["Factuality"], random_state=seed
    )

    print(f"\nSplit sizes → train: {len(train)}  val: {len(val)}  test: {len(test)}")
    return train.reset_index(drop=True), \
           val.reset_index(drop=True), \
           test.reset_index(drop=True)


def print_label_distribution(df: pd.DataFrame, split_name: str):
    counts = df["Factuality"].value_counts()
    total  = len(df)
    print(f"\n  {split_name} ({total} samples):")
    for label, count in counts.items():
        print(f"    {label:<12} {count:>6}  ({count / total * 100:.1f}%)")


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------
def run_experiment(params: dict, train_samples, val_samples, test_samples,
                   train_df, device) -> dict:
    """Run one training experiment and return a results dict."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("\n" + "=" * 60)
    print(f"  EXPERIMENT  [{timestamp}]")
    print("=" * 60)
    print(f"  Parameters: {json.dumps(params, indent=4)}")

    # ---- Class weights ----
    class_weights = None
    if params.get("weighted", False):
        train_labels = train_df["Factuality"].values
        weights = compute_class_weight(
            "balanced",
            classes=np.array(sorted(LABEL2ID, key=LABEL2ID.get)),
            y=train_labels,
        )
        class_weights = torch.tensor(weights, dtype=torch.float)
        print(f"  Weighted loss: {dict(zip(LABEL2ID.keys(), weights.round(3)))}")

    # ---- Config ----
    config = TrainingConfig(
        model_name              = params.get("model", "bert"),
        num_epochs              = params.get("epochs", 15),
        batch_size              = params.get("batch_size", 16),
        learning_rate           = params.get("lr", 2e-5),
        dropout                 = params.get("dropout", 0.0),
        freeze_encoder          = params.get("freeze_encoder", False),
        label_smoothing         = params.get("label_smoothing", 0.0),
        focal_loss_gamma        = params.get("focal_gamma", 0.0),
        oversample              = params.get("oversample", False),
        early_stopping_patience = params.get("patience", 3),
        device                  = device,
        save_dir                = f"checkpoints/{params.get('model', 'bert')}",
    )
    trainer = FactualityTrainer(config)

    # ---- Train ----
    print(f"\n  Training [{config.model_name.upper()}]...")
    train_history = trainer.train(train_samples, val_samples, class_weights=class_weights)

    # ---- Evaluate ----
    test_ds = FactualityDataset(test_samples, trainer.tokenizer, config.max_length)
    test_dl = DataLoader(test_ds, batch_size=config.batch_size)
    acc, macro_f1, report = trainer.evaluate(test_dl)
    per_class = trainer.last_eval_dict   # structured per-class metrics

    print("\n" + "-" * 60)
    print("  Test Results")
    print("-" * 60)
    print(report)
    print(f"  Test accuracy:  {acc:.4f}")
    print(f"  Test macro-F1:  {macro_f1:.4f}")
    print(f"\n  Training: {train_history['epochs_trained']} epochs, "
          f"final train_acc={train_history['final_train_acc']:.4f}, "
          f"final train_loss={train_history['final_train_loss']:.4f}, "
          f"best val_f1={train_history['best_val_f1']}")

    # ---- Sample predictions ----
    preds = trainer.predict(test_samples[:5])
    sample_preds = []
    for i, p in enumerate(preds):
        true_label = test_samples[i]["label"]
        sample_preds.append({
            "claim":      p["claim"],
            "evidence":   p["evidence"][:150],
            "predicted":  p["label"],
            "confidence": round(p["confidence"], 4),
            "true_label": true_label,
        })
        print(f"\n  Claim    : {p['claim']}")
        print(f"  Evidence : {p['evidence'][:120]}...")
        print(f"  → Pred: {p['label']} ({p['confidence']:.3f})  |  True: {true_label}")

    # ---- Build result ----
    result = {
        "timestamp":             timestamp,
        "parameters":            params,
        "training": {
            "epochs_trained":    train_history["epochs_trained"],
            "final_train_acc":   train_history["final_train_acc"],
            "final_train_loss":  train_history["final_train_loss"],
            "best_val_f1":       train_history["best_val_f1"],
            "history":           train_history["history"],
        },
        "test_accuracy":         round(acc, 4),
        "test_macro_f1":         round(macro_f1, 4),
        "test_per_class":        {
            label: {
                "precision": round(per_class[label]["precision"], 4),
                "recall":    round(per_class[label]["recall"], 4),
                "f1":        round(per_class[label]["f1-score"], 4),
                "support":   per_class[label]["support"],
            }
            for label in ["Fact", "Probable", "Possible", "Uncommitted"]
        },
        "classification_report": report,
        "sample_predictions":    sample_preds,
    }

    # ---- Save to JSON ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_tag = params.get("model", "bert")
    result_path = os.path.join(RESULTS_DIR, f"{model_tag}_{timestamp}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {result_path}")

    # ---- Append to summary CSV ----
    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    file_exists = os.path.exists(summary_path)
    flat_row = {
        "timestamp":       timestamp,
        "model":           params.get("model", "bert"),
        "epochs":          params.get("epochs", 5),
        "epochs_trained":  train_history["epochs_trained"],
        "batch_size":      params.get("batch_size", 16),
        "lr":              params.get("lr", 2e-5),
        "dropout":         params.get("dropout", 0.2),
        "weighted":        params.get("weighted", False),
        "label_smoothing": params.get("label_smoothing", 0.1),
        "focal_gamma":     params.get("focal_gamma", 0.0),
        "oversample":      params.get("oversample", False),
        "patience":        params.get("patience", 3),
        "freeze_encoder":  params.get("freeze_encoder", False),
        "final_train_acc": train_history["final_train_acc"],
        "final_train_loss": train_history["final_train_loss"],
        "best_val_f1":     train_history["best_val_f1"],
        "test_accuracy":   round(acc, 4),
        "test_macro_f1":   round(macro_f1, 4),
        "test_f1_fact": round(per_class["Fact"]["f1-score"], 4),
        "test_f1_probable": round(per_class["Probable"]["f1-score"], 4),
        "test_f1_posssible": round(per_class["Possible"]["f1-score"], 4),
        "test_f1_uncommitted": round(per_class["Uncommitted"]["f1-score"], 4),
    }
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=flat_row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(flat_row)
    print(f"  Summary appended → {summary_path}")

    # ---- Cleanup ----
    del trainer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()

    # Single-run CLI args
    parser.add_argument("--model",
                        choices=["bert", "biobert", "pubmedbert"],
                        default="bert")
    parser.add_argument("--epochs",          type=int,   default=5)
    parser.add_argument("--batch_size",      type=int,   default=16)
    parser.add_argument("--lr",              type=float, default=2e-5)
    parser.add_argument("--dropout",         type=float, default=0.2)
    parser.add_argument("--freeze_encoder",  action="store_true")
    parser.add_argument("--weighted",        action="store_true",
                        help="Use weighted cross-entropy loss")
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--focal_gamma",     type=float, default=0.0,
                        help="Focal loss gamma (0 = standard CE, try 2.0)")
    parser.add_argument("--oversample",      action="store_true",
                        help="Oversample minority classes in training")
    parser.add_argument("--patience",        type=int,   default=3,
                        help="Early stopping patience (0 = off)")
    parser.add_argument("--data",            type=str,   default=FACTUALITY_CSV_PATH)

    # Batch-run config file
    parser.add_argument("--config",          type=str,   default=None,
                        help="Path to JSON file with a list of experiment configs")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load & preprocess (shared across all runs) ----
    print("Loading data...")
    df = load_factuality_csv(args.data)
    df = preprocess(df)

    train_df, val_df, test_df = split_data(df)

    print("\nLabel distributions:")
    print_label_distribution(train_df, "Train")
    print_label_distribution(val_df,   "Val")
    print_label_distribution(test_df,  "Test")

    train_samples = df_to_samples(train_df)
    val_samples   = df_to_samples(val_df)
    test_samples  = df_to_samples(test_df)

    # ---- Build experiment list ----
    if args.config:
        with open(args.config) as f:
            experiments = json.load(f)
        print(f"\nLoaded {len(experiments)} experiments from {args.config}")
    else:
        experiments = [{
            "model":           args.model,
            "epochs":          args.epochs,
            "batch_size":      args.batch_size,
            "lr":              args.lr,
            "dropout":         args.dropout,
            "freeze_encoder":  args.freeze_encoder,
            "weighted":        args.weighted,
            "label_smoothing": args.label_smoothing,
            "focal_gamma":     args.focal_gamma,
            "oversample":      args.oversample,
            "patience":        args.patience,
        }]

    # ---- Run experiments ----
    all_results = []
    for i, params in enumerate(experiments, 1):
        print(f"\n{'#' * 60}")
        print(f"  Experiment {i}/{len(experiments)}")
        print(f"{'#' * 60}")

        result = run_experiment(params, train_samples, val_samples, test_samples,
                                train_df, device)
        all_results.append(result)

    # ---- Final summary ----
    if len(all_results) > 1:
        print(f"\n{'=' * 60}")
        print(f"  ALL EXPERIMENTS — ranked by test macro-F1")
        print(f"{'=' * 60}")
        all_results.sort(key=lambda r: r["test_macro_f1"], reverse=True)
        for rank, r in enumerate(all_results, 1):
            p = r["parameters"]
            print(f"  #{rank}  F1={r['test_macro_f1']:.4f}  acc={r['test_accuracy']:.4f}  "
                  f"model={p.get('model','bert')}  lr={p.get('lr',2e-5)}  "
                  f"dropout={p.get('dropout',0.2)}  weighted={p.get('weighted',False)}  "
                  f"smoothing={p.get('label_smoothing',0.0)}")

    print(f"\nAll results saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()