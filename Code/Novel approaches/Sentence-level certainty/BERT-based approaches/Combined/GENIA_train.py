"""
GENIA_train.py — Multitask factuality + polarity classification.

Single run:
    python GENIA_train.py --model bert --weighted --patience 3

Batch runs:
    python GENIA_train.py --config experiments.json

Results saved to results/<model>_<timestamp>.json and results/summary.csv.

Two tasks sharing one encoder:
    Head 1: Factuality  (Certain / Probable / Doubtful)
    Head 2: Polarity    (Positive / Negative)
"""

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
    TrainingConfig, MultitaskTrainer, MultitaskDataset,
    FACT_LABEL2ID, POL_LABEL2ID,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
GENIA_CSV_PATH = "combined_relations_cleaned.csv"
RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_genia_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    return df


def df_to_samples(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows into multitask sample dicts."""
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


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    initial = len(df)

    required = ["Factuality", "Polarity", "clue_text", "Cause", "Theme", "Relation_type"]
    df = df.dropna(subset=required)
    after_na = len(df)

    df = df[df["Factuality"].isin(FACT_LABEL2ID.keys())]
    df = df[df["Polarity"].isin(POL_LABEL2ID.keys())]
    after_labels = len(df)

    df["clue_text"] = df["clue_text"].str.strip()
    df["Cause"]     = df["Cause"].str.strip()
    df["Theme"]     = df["Theme"].str.strip()

    print(f"\nPreprocessing:")
    print(f"  Dropped NaN:              {initial - after_na}")
    print(f"  Dropped invalid labels:   {after_na - after_labels}")
    print(f"  Final:                    {initial} → {len(df)} samples")
    print(f"\nFactuality distribution:")
    print(df["Factuality"].value_counts().to_string())
    print(f"\nPolarity distribution:")
    print(df["Polarity"].value_counts().to_string())
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame,
               val_size: float  = 0.1,
               test_size: float = 0.1,
               seed: int        = 42):
    """Stratified split on factuality (primary task)."""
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


def print_label_distributions(df: pd.DataFrame, split_name: str):
    total = len(df)
    print(f"\n  {split_name} ({total} samples):")

    print(f"    Factuality:")
    for label, count in df["Factuality"].value_counts().items():
        print(f"      {label:<12} {count:>6}  ({count / total * 100:.1f}%)")

    print(f"    Polarity:")
    for label, count in df["Polarity"].value_counts().items():
        print(f"      {label:<12} {count:>6}  ({count / total * 100:.1f}%)")


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------
def run_experiment(params: dict, train_samples, val_samples, test_samples,
                   train_df, device) -> dict:
    torch.cuda.set_per_process_memory_fraction(0.4, device=0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("\n" + "=" * 60)
    print(f"  EXPERIMENT  [{timestamp}]")
    print("=" * 60)
    print(f"  Parameters: {json.dumps(params, indent=4)}")

    # ---- Class weights ----
    fact_weights, pol_weights = None, None
    if params.get("weighted", False):
        # Factuality weights
        fw = compute_class_weight(
            "balanced",
            classes=np.array(sorted(FACT_LABEL2ID, key=FACT_LABEL2ID.get)),
            y=train_df["Factuality"].values,
        )
        fact_weights = torch.tensor(fw, dtype=torch.float)
        print(f"  Factuality weights: {dict(zip(FACT_LABEL2ID.keys(), fw.round(3)))}")

        # Polarity weights
        pw = compute_class_weight(
            "balanced",
            classes=np.array(sorted(POL_LABEL2ID, key=POL_LABEL2ID.get)),
            y=train_df["Polarity"].values,
        )
        pol_weights = torch.tensor(pw, dtype=torch.float)
        print(f"  Polarity weights:   {dict(zip(POL_LABEL2ID.keys(), pw.round(3)))}")

    # ---- Config ----
    config = TrainingConfig(
        model_name              = params.get("model", "bert"),
        num_epochs              = params.get("epochs", 15),
        batch_size              = params.get("batch_size", 16),
        learning_rate           = params.get("lr", 2e-5),
        dropout                 = params.get("dropout", 0.0),
        freeze_encoder          = params.get("freeze_encoder", False),
        label_smoothing         = params.get("label_smoothing", 0.0),
        polarity_loss_weight    = params.get("polarity_loss_weight", 1.0),
        early_stopping_patience = params.get("patience", 2),
        device                  = device,
        save_dir                = f"checkpoints/{params.get('model', 'bert')}",
    )
    trainer = MultitaskTrainer(config)

    # ---- Train ----
    print(f"\n  Training [{config.model_name.upper()}]...")
    train_history = trainer.train(
        train_samples, val_samples,
        fact_class_weights=fact_weights,
        pol_class_weights=pol_weights,
    )

    # ---- Evaluate ----
    test_ds = MultitaskDataset(test_samples, trainer.tokenizer, config.max_length)
    test_dl = DataLoader(test_ds, batch_size=config.batch_size)
    test_metrics = trainer.evaluate(test_dl)
    tf = test_metrics["factuality"]
    tp = test_metrics["polarity"]

    print("\n" + "-" * 60)
    print("  Test Results — Factuality")
    print("-" * 60)
    print(tf["report"])
    print(f"  Accuracy:  {tf['accuracy']:.4f}")
    print(f"  Macro-F1:  {tf['macro_f1']:.4f}")

    print("\n" + "-" * 60)
    print("  Test Results — Polarity")
    print("-" * 60)
    print(tp["report"])
    print(f"  Accuracy:  {tp['accuracy']:.4f}")
    print(f"  Macro-F1:  {tp['macro_f1']:.4f}")

    print(f"\n  Training: {train_history['epochs_trained']} epochs, "
          f"final fact_acc={train_history['final_train_fact_acc']:.4f}, "
          f"pol_acc={train_history['final_train_pol_acc']:.4f}, "
          f"best val_fact_f1={train_history['best_val_fact_f1']}")

    # ---- Sample predictions ----
    preds = trainer.predict(test_samples[:5])
    sample_preds = []
    for i, p in enumerate(preds):
        true_fact = test_samples[i]["factuality_label"]
        true_pol  = test_samples[i]["polarity_label"]
        sample_preds.append({
            "claim":      p["claim"],
            "evidence":   p["evidence"][:150],
            "pred_fact":  p["factuality"],
            "pred_pol":   p["polarity"],
            "fact_conf":  p["factuality_conf"],
            "pol_conf":   p["polarity_conf"],
            "true_fact":  true_fact,
            "true_pol":   true_pol,
        })
        print(f"\n  Claim    : {p['claim']}")
        print(f"  Evidence : {p['evidence'][:120]}...")
        print(f"  → Fact: {p['factuality']} ({p['factuality_conf']:.3f})  |  True: {true_fact}")
        print(f"  → Pol:  {p['polarity']} ({p['polarity_conf']:.3f})  |  True: {true_pol}")

    # ---- Build result ----
    result = {
        "timestamp":  timestamp,
        "parameters": params,
        "training": {
            "epochs_trained":       train_history["epochs_trained"],
            "final_train_loss":     train_history["final_train_loss"],
            "final_train_fact_acc": train_history["final_train_fact_acc"],
            "final_train_pol_acc":  train_history["final_train_pol_acc"],
            "best_val_fact_f1":     train_history["best_val_fact_f1"],
            "history":              train_history["history"],
        },
        "test_factuality": {
            "accuracy":  tf["accuracy"],
            "macro_f1":  tf["macro_f1"],
            "per_class": {
                label: {
                    "precision": round(tf["report_dict"][label]["precision"], 4),
                    "recall":    round(tf["report_dict"][label]["recall"], 4),
                    "f1":        round(tf["report_dict"][label]["f1-score"], 4),
                    "support":   tf["report_dict"][label]["support"],
                }
                for label in FACT_LABEL2ID.keys()
            },
            "report": tf["report"],
        },
        "test_polarity": {
            "accuracy":  tp["accuracy"],
            "macro_f1":  tp["macro_f1"],
            "per_class": {
                label: {
                    "precision": round(tp["report_dict"][label]["precision"], 4),
                    "recall":    round(tp["report_dict"][label]["recall"], 4),
                    "f1":        round(tp["report_dict"][label]["f1-score"], 4),
                    "support":   tp["report_dict"][label]["support"],
                }
                for label in POL_LABEL2ID.keys()
            },
            "report": tp["report"],
        },
        "sample_predictions": sample_preds,
    }

    # ---- Save JSON ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model_tag   = params.get("model", "bert")
    result_path = os.path.join(RESULTS_DIR, f"{model_tag}_{timestamp}.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {result_path}")

    # ---- Append to summary CSV ----
    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    file_exists  = os.path.exists(summary_path)
    flat_row = {
        "timestamp":            timestamp,
        "model":                params.get("model", "bert"),
        "epochs":               params.get("epochs", 5),
        "epochs_trained":       train_history["epochs_trained"],
        "batch_size":           params.get("batch_size", 16),
        "lr":                   params.get("lr", 2e-5),
        "dropout":              params.get("dropout", 0.2),
        "weighted":             params.get("weighted", False),
        "label_smoothing":      params.get("label_smoothing", 0.1),
        "polarity_loss_weight": params.get("polarity_loss_weight", 1.0),
        "patience":             params.get("patience", 3),
        "freeze_encoder":       params.get("freeze_encoder", False),
        "final_train_fact_acc": train_history["final_train_fact_acc"],
        "final_train_pol_acc":  train_history["final_train_pol_acc"],
        "best_val_fact_f1":     train_history["best_val_fact_f1"],
        "test_fact_acc":        tf["accuracy"],
        "test_fact_macro_f1":   tf["macro_f1"],
        "test_fact_f1_certain": round(tf["report_dict"]["Certain"]["f1-score"], 4),
        "test_fact_f1_probable": round(tf["report_dict"]["Probable"]["f1-score"], 4),
        "test_fact_f1_doubtful": round(tf["report_dict"]["Doubtful"]["f1-score"], 4),
        "test_pol_acc":         tp["accuracy"],
        "test_pol_macro_f1":    tp["macro_f1"],
        "test_pol_f1_positive": round(tp["report_dict"]["Positive"]["f1-score"], 4),
        "test_pol_f1_negative": round(tp["report_dict"]["Negative"]["f1-score"], 4),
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

    parser.add_argument("--model",
                        choices=["bert", "biobert", "pubmedbert"],
                        default="bert")
    parser.add_argument("--epochs",          type=int,   default=5)
    parser.add_argument("--batch_size",      type=int,   default=16)
    parser.add_argument("--lr",              type=float, default=2e-5)
    parser.add_argument("--dropout",         type=float, default=0.2)
    parser.add_argument("--freeze_encoder",  action="store_true")
    parser.add_argument("--weighted",        action="store_true",
                        help="Use weighted cross-entropy for both tasks")
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--polarity_loss_weight", type=float, default=1.0,
                        help="Weight α for polarity loss: L = L_fact + α·L_pol")
    parser.add_argument("--patience",        type=int,   default=3,
                        help="Early stopping patience (0 = off)")
    parser.add_argument("--data",            type=str,   default=GENIA_CSV_PATH)
    parser.add_argument("--config",          type=str,   default=None,
                        help="JSON file with list of experiment configs")

    args   = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load & preprocess ----
    print("Loading data...")
    df = load_genia_csv(args.data)
    df = preprocess(df)

    train_df, val_df, test_df = split_data(df)

    print("\nLabel distributions:")
    print_label_distributions(train_df, "Train")
    print_label_distributions(val_df,   "Val")
    print_label_distributions(test_df,  "Test")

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
            "model":                args.model,
            "epochs":               args.epochs,
            "batch_size":           args.batch_size,
            "lr":                   args.lr,
            "dropout":              args.dropout,
            "freeze_encoder":       args.freeze_encoder,
            "weighted":             args.weighted,
            "label_smoothing":      args.label_smoothing,
            "polarity_loss_weight": args.polarity_loss_weight,
            "patience":             args.patience,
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
        print(f"  ALL EXPERIMENTS — ranked by test factuality macro-F1")
        print(f"{'=' * 60}")
        all_results.sort(key=lambda r: r["test_factuality"]["macro_f1"], reverse=True)
        for rank, r in enumerate(all_results, 1):
            p  = r["parameters"]
            tf = r["test_factuality"]
            tp = r["test_polarity"]
            print(f"  #{rank}  fact_F1={tf['macro_f1']:.4f}  pol_F1={tp['macro_f1']:.4f}  "
                  f"model={p.get('model','bert')}  lr={p.get('lr',2e-5)}  "
                  f"α={p.get('polarity_loss_weight',1.0)}  "
                  f"weighted={p.get('weighted',False)}")

    print(f"\nAll results saved in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
