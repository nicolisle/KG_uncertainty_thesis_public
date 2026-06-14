"""
Multitask Factuality & Polarity Classification using BERT, BioBERT, PubMedBERT.

Architecture:
    Shared BERT encoder
        → Head 1: Factuality  (Certain / Probable / Doubtful)
        → Head 2: Polarity    (Positive / Negative)

The two heads share the [CLS] representation from the encoder.
Combined loss:  L = L_factuality + α · L_polarity
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Label schemes (two separate tasks)
# ---------------------------------------------------------------------------
FACT_LABEL2ID = {"Certain": 0, "Probable": 1, "Doubtful": 2}
FACT_ID2LABEL = {v: k for k, v in FACT_LABEL2ID.items()}
NUM_FACT_LABELS = len(FACT_LABEL2ID)

POL_LABEL2ID = {"Positive": 0, "Negative": 1}
POL_ID2LABEL = {v: k for k, v in POL_LABEL2ID.items()}
NUM_POL_LABELS = len(POL_LABEL2ID)

# ---------------------------------------------------------------------------
# Supported model variants
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "bert":        "bert-base-uncased",
    "biobert":     "dmis-lab/biobert-v1.1",
    "pubmedbert":  "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class TrainingConfig:
    model_name:      str   = "bert"          # key in MODEL_REGISTRY
    max_length:      int   = 256
    batch_size:      int   = 16
    learning_rate:   float = 2e-5
    num_epochs:      int   = 5
    warmup_ratio:    float = 0.1
    weight_decay:    float = 0.01
    dropout:         float = 0.2
    label_smoothing: float = 0.0             # 0.0 = off, try 0.1
    polarity_loss_weight: float = 1.0        # α in: L = L_fact + α · L_pol
    early_stopping_patience: int = 0         # 0 = off
    freeze_encoder:  bool  = False
    device:          str   = field(default_factory=lambda: (
                                 "cuda" if torch.cuda.is_available() else "cpu"))
    save_dir:        str   = "checkpoints"
    seed:            int   = 42


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MultitaskDataset(Dataset):
    """
    Each sample must contain:
        entity1, relation, entity2, evidence,
        factuality_label  (Certain / Probable / Doubtful),
        polarity_label    (Positive / Negative)
    """

    def __init__(self, samples: list[dict], tokenizer, max_length: int = 256):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = samples

    @staticmethod
    def format_claim(sample: dict) -> str:
        if "claim" in sample:
            return sample["claim"]
        cause    = sample["entity1"].strip()
        reg_type = sample["relation"].strip()
        theme    = sample["entity2"].strip()
        return f"Claim: {cause} {reg_type} {theme}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample   = self.samples[idx]
        claim    = self.format_claim(sample)
        evidence = sample["evidence"].strip()

        fact_id = FACT_LABEL2ID.get(sample.get("factuality_label", ""), -1)
        pol_id  = POL_LABEL2ID.get(sample.get("polarity_label", ""), -1)

        encoding = self.tokenizer(
            claim,
            evidence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding.get("token_type_ids",
                                           torch.zeros(self.max_length, dtype=torch.long)
                              ).squeeze(0),
            "factuality_label": torch.tensor(fact_id, dtype=torch.long),
            "polarity_label":   torch.tensor(pol_id,  dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MultitaskBERTClassifier(nn.Module):
    """
    Shared BERT encoder with two classification heads:
        [CLS] → factuality_head → (batch, 3)
        [CLS] → polarity_head   → (batch, 2)
    """

    def __init__(self, model_name_or_path: str,
                 dropout: float = 0.2, freeze_encoder: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden       = self.encoder.config.hidden_size

        self.factuality_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, NUM_FACT_LABELS),
        )

        self.polarity_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, NUM_POL_LABELS),
        )

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            logger.info("Encoder weights frozen — training heads only.")

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs  = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_repr = outputs.last_hidden_state[:, 0, :]       # (batch, hidden)

        fact_logits = self.factuality_head(cls_repr)         # (batch, 3)
        pol_logits  = self.polarity_head(cls_repr)           # (batch, 2)

        return fact_logits, pol_logits


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class MultitaskTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        torch.manual_seed(config.seed)

        model_path     = MODEL_REGISTRY[config.model_name]
        logger.info(f"Loading tokenizer & model from: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model     = MultitaskBERTClassifier(
                             model_path,
                             dropout        = config.dropout,
                             freeze_encoder = config.freeze_encoder,
                         ).to(config.device)

    # ------------------------------------------------------------------
    def build_dataloaders(self, train_samples, val_samples=None):
        train_ds = MultitaskDataset(train_samples, self.tokenizer, self.config.max_length)
        train_dl = DataLoader(train_ds, batch_size=self.config.batch_size,
                              shuffle=True, num_workers=0)
        val_dl = None
        if val_samples:
            val_ds = MultitaskDataset(val_samples, self.tokenizer, self.config.max_length)
            val_dl = DataLoader(val_ds, batch_size=self.config.batch_size,
                                shuffle=False, num_workers=0)
        return train_dl, val_dl

    # ------------------------------------------------------------------
    def train(self, train_samples: list[dict],
              val_samples: Optional[list[dict]] = None,
              fact_class_weights: Optional[torch.Tensor] = None,
              pol_class_weights: Optional[torch.Tensor] = None) -> dict:
        """Train and return history dict."""
        train_dl, val_dl = self.build_dataloaders(train_samples, val_samples)
        cfg = self.config

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
        )

        total_steps  = len(train_dl) * cfg.num_epochs
        warmup_steps = int(total_steps * cfg.warmup_ratio)
        scheduler    = self._get_scheduler(optimizer, warmup_steps, total_steps)

        # ---- Loss functions ----
        fact_loss_kwargs, pol_loss_kwargs = {}, {}
        if fact_class_weights is not None:
            fact_loss_kwargs["weight"] = fact_class_weights.to(cfg.device)
            logger.info(f"Factuality weights: {fact_class_weights.tolist()}")
        if pol_class_weights is not None:
            pol_loss_kwargs["weight"] = pol_class_weights.to(cfg.device)
            logger.info(f"Polarity weights: {pol_class_weights.tolist()}")
        if cfg.label_smoothing > 0:
            fact_loss_kwargs["label_smoothing"] = cfg.label_smoothing
            pol_loss_kwargs["label_smoothing"]  = cfg.label_smoothing
            logger.info(f"Label smoothing: {cfg.label_smoothing}")

        fact_loss_fn = nn.CrossEntropyLoss(**fact_loss_kwargs)
        pol_loss_fn  = nn.CrossEntropyLoss(**pol_loss_kwargs)
        alpha        = cfg.polarity_loss_weight
        logger.info(f"Loss = L_factuality + {alpha} * L_polarity")

        # ---- Early stopping ----
        best_val_f1       = -1.0
        epochs_no_improve = 0
        patience          = cfg.early_stopping_patience
        if patience > 0 and val_dl:
            logger.info(f"Early stopping: patience={patience} (factuality macro-F1)")

        os.makedirs(cfg.save_dir, exist_ok=True)
        history = []

        for epoch in range(1, cfg.num_epochs + 1):
            self.model.train()
            total_loss = 0.0
            fact_correct, pol_correct, total = 0, 0, 0

            pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{cfg.num_epochs}", unit="batch")
            for batch in pbar:
                batch = {k: v.to(cfg.device) for k, v in batch.items()}
                fact_logits, pol_logits = self.model(
                    batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
                )

                loss_fact = fact_loss_fn(fact_logits, batch["factuality_label"])
                loss_pol  = pol_loss_fn(pol_logits,   batch["polarity_label"])
                loss      = loss_fact + alpha * loss_pol

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                bs = len(batch["factuality_label"])
                total_loss   += loss.item() * bs
                fact_correct += (fact_logits.argmax(-1) == batch["factuality_label"]).sum().item()
                pol_correct  += (pol_logits.argmax(-1)  == batch["polarity_label"]).sum().item()
                total        += bs

                pbar.set_postfix({
                    "loss":     f"{total_loss / total:.4f}",
                    "fact_acc": f"{fact_correct / total:.4f}",
                    "pol_acc":  f"{pol_correct / total:.4f}",
                })

            avg_loss  = total_loss / total
            fact_acc  = fact_correct / total
            pol_acc   = pol_correct / total
            log_msg   = (f"Epoch {epoch}/{cfg.num_epochs}  loss={avg_loss:.4f}  "
                         f"fact_acc={fact_acc:.4f}  pol_acc={pol_acc:.4f}")

            epoch_record = {
                "epoch":         epoch,
                "train_loss":    round(avg_loss, 4),
                "train_fact_acc": round(fact_acc, 4),
                "train_pol_acc":  round(pol_acc, 4),
            }

            # ---- validate ----
            if val_dl:
                val_metrics = self.evaluate(val_dl)
                vf = val_metrics["factuality"]
                vp = val_metrics["polarity"]
                log_msg += (f"  val_fact_f1={vf['macro_f1']:.4f}  "
                            f"val_pol_f1={vp['macro_f1']:.4f}")
                epoch_record["val_fact_acc"]  = vf["accuracy"]
                epoch_record["val_fact_f1"]   = vf["macro_f1"]
                epoch_record["val_pol_acc"]   = vp["accuracy"]
                epoch_record["val_pol_f1"]    = vp["macro_f1"]

                if vf["macro_f1"] > best_val_f1:
                    best_val_f1       = vf["macro_f1"]
                    epochs_no_improve = 0
                    self._save(epoch)
                else:
                    epochs_no_improve += 1

            history.append(epoch_record)
            logger.info(log_msg)

            if patience > 0 and val_dl and epochs_no_improve >= patience:
                logger.info(
                    f"Early stopping: no improvement for {patience} epochs. "
                    f"Best factuality macro-F1: {best_val_f1:.4f}"
                )
                break

        if not val_dl:
            self._save(cfg.num_epochs)

        return {
            "epochs_trained":     len(history),
            "final_train_loss":   history[-1]["train_loss"],
            "final_train_fact_acc": history[-1]["train_fact_acc"],
            "final_train_pol_acc":  history[-1]["train_pol_acc"],
            "best_val_fact_f1":   round(best_val_f1, 4) if val_dl else None,
            "history":            history,
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, dataloader) -> dict:
        """
        Returns dict with 'factuality' and 'polarity' sub-dicts, each containing:
            accuracy, macro_f1, report (str), report_dict (dict)
        """
        self.model.eval()
        all_fact_preds, all_fact_labels = [], []
        all_pol_preds,  all_pol_labels  = [], []
        cfg = self.config

        for batch in dataloader:
            batch = {k: v.to(cfg.device) for k, v in batch.items()}
            fact_logits, pol_logits = self.model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
            )
            all_fact_preds.extend(fact_logits.argmax(-1).cpu().numpy())
            all_fact_labels.extend(batch["factuality_label"].cpu().numpy())
            all_pol_preds.extend(pol_logits.argmax(-1).cpu().numpy())
            all_pol_labels.extend(batch["polarity_label"].cpu().numpy())

        def _metrics(labels, preds, id2label, num_labels):
            target_names = [id2label[i] for i in range(num_labels)]
            acc      = float(np.mean(np.array(preds) == np.array(labels)))
            macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
            report   = classification_report(
                labels, preds, labels=list(range(num_labels)),
                target_names=target_names, zero_division=0,
            )
            report_dict = classification_report(
                labels, preds, labels=list(range(num_labels)),
                target_names=target_names, zero_division=0, output_dict=True,
            )
            return {
                "accuracy":    round(acc, 4),
                "macro_f1":    round(macro_f1, 4),
                "report":      report,
                "report_dict": report_dict,
            }

        return {
            "factuality": _metrics(all_fact_labels, all_fact_preds,
                                   FACT_ID2LABEL, NUM_FACT_LABELS),
            "polarity":   _metrics(all_pol_labels, all_pol_preds,
                                   POL_ID2LABEL, NUM_POL_LABELS),
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, samples: list[dict]) -> list[dict]:
        dataset    = MultitaskDataset(samples, self.tokenizer, self.config.max_length)
        dataloader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        self.model.eval()

        all_fact_probs, all_pol_probs = [], []
        for batch in dataloader:
            batch = {k: v.to(self.config.device) for k, v in batch.items()}
            fact_logits, pol_logits = self.model(
                batch["input_ids"], batch["attention_mask"], batch["token_type_ids"]
            )
            all_fact_probs.extend(torch.softmax(fact_logits, -1).cpu().numpy())
            all_pol_probs.extend(torch.softmax(pol_logits, -1).cpu().numpy())

        results = []
        for sample, fprobs, pprobs in zip(samples, all_fact_probs, all_pol_probs):
            fact_id = int(np.argmax(fprobs))
            pol_id  = int(np.argmax(pprobs))
            results.append({
                "claim":               MultitaskDataset.format_claim(sample),
                "evidence":            sample["evidence"],
                "factuality":          FACT_ID2LABEL[fact_id],
                "factuality_conf":     round(float(fprobs[fact_id]), 4),
                "factuality_scores":   {FACT_ID2LABEL[i]: round(float(fprobs[i]), 4)
                                        for i in range(NUM_FACT_LABELS)},
                "polarity":            POL_ID2LABEL[pol_id],
                "polarity_conf":       round(float(pprobs[pol_id]), 4),
                "polarity_scores":     {POL_ID2LABEL[i]: round(float(pprobs[i]), 4)
                                        for i in range(NUM_POL_LABELS)},
            })
        return results

    # ------------------------------------------------------------------
    def _save(self, epoch: int):
        path = os.path.join(self.config.save_dir,
                            f"{self.config.model_name}_epoch{epoch}.pt")
        torch.save(self.model.state_dict(), path)
        logger.info(f"Checkpoint saved → {path}")

    def load(self, checkpoint_path: str):
        self.model.load_state_dict(
            torch.load(checkpoint_path, map_location=self.config.device))
        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    # ------------------------------------------------------------------
    @staticmethod
    def _get_scheduler(optimizer, warmup_steps, total_steps):
        from torch.optim.lr_scheduler import LambdaLR

        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / max(1, warmup_steps)
            progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 1.0 - progress)

        return LambdaLR(optimizer, lr_lambda)
