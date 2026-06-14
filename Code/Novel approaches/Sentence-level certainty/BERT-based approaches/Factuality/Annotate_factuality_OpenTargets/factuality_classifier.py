import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Label scheme
# ---------------------------------------------------------------------------
LABEL2ID = {"Fact": 0, "Probable": 1, "Possible": 2, "Uncommitted": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy/confident predictions so the model
    focuses on hard, uncertain samples (often from minority classes).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma:           focusing parameter (0 = standard CE, 2 = typical)
        alpha:           per-class weights (tensor of shape [num_classes]) or None
        label_smoothing: optional label smoothing factor
    """

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(-1)

        # Apply label smoothing to targets
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.zeros_like(logits)
                smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            smooth_targets = torch.zeros_like(logits)
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0)

        log_probs = torch.log_softmax(logits, dim=-1)
        probs     = torch.exp(log_probs)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - probs) ** self.gamma

        # Per-class alpha weighting
        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            alpha_weight = alpha.unsqueeze(0).expand_as(logits)
            focal_weight = focal_weight * alpha_weight

        loss = -focal_weight * smooth_targets * log_probs
        return loss.sum(dim=-1).mean()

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
    dropout:         float = 0.0
    label_smoothing: float = 0.0             # 0.0 = off, try 0.1
    focal_loss_gamma: float = 0.0            # 0.0 = standard CE, try 2.0
    oversample:      bool  = False           # oversample minority classes
    early_stopping_patience: int = 3         # 0 = off
    freeze_encoder:  bool  = False
    device:          str   = field(default_factory=lambda: (
                                 "cuda" if torch.cuda.is_available() else "cpu"))
    save_dir:        str   = "checkpoints"
    seed:            int   = 42


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FactualityDataset(Dataset):
    """
    Each sample: (claim_str, evidence_str, label_str)

    The claim is formatted as:
        "Claim: <cause> <regulation_type> <theme>"
    and concatenated with the evidence via the tokenizer's [SEP] token.
    """

    def __init__(self, samples: list[dict], tokenizer, max_length: int = 256):
        """
        Args:
            samples: list of dicts with keys:
                     'entity1' (cause), 'relation' (regulation type),
                     'entity2' (theme), 'evidence' (clue_text), 'label'
                     OR pre-formatted 'claim' + 'evidence' + 'label'
            tokenizer: HuggingFace tokenizer
            max_length: maximum token length
        """
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = samples

    @staticmethod
    def format_claim(sample: dict) -> str:
        """Convert a structured triple into a readable claim string."""
        if "claim" in sample:                        # already formatted
            return sample["claim"]
        cause     = sample["entity1"].strip()
        reg_type  = sample["relation"].strip()
        theme     = sample["entity2"].strip()
        return f"Claim: {cause} {reg_type} {theme}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample   = self.samples[idx]
        claim    = self.format_claim(sample)
        evidence = sample["evidence"].strip()
        label_id = LABEL2ID[sample["label"]] if "label" in sample else -1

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
            "label":          torch.tensor(label_id, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class BERTFactualityClassifier(nn.Module):
    """
    Downstream factuality classifier built on top of any BERT-family encoder.

    Architecture:
        [CLS] embedding  →  Dropout  →  Linear(hidden, hidden//2)
                         →  GELU     →  Dropout
                         →  Linear(hidden//2, num_labels)
    """

    def __init__(self, model_name_or_path: str, num_labels: int = NUM_LABELS,
                 dropout: float = 0.1, freeze_encoder: bool = False):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(model_name_or_path)
        hidden          = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_labels),
        )

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            logger.info("Encoder weights frozen — training head only.")

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # Use [CLS] token representation
        cls_repr = outputs.last_hidden_state[:, 0, :]   # (batch, hidden)
        logits   = self.classifier(cls_repr)             # (batch, num_labels)
        return logits


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class FactualityTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config
        torch.manual_seed(config.seed)

        model_path      = MODEL_REGISTRY[config.model_name]
        logger.info(f"Loading tokenizer & model from: {model_path}")

        self.tokenizer  = AutoTokenizer.from_pretrained(model_path)
        self.model      = BERTFactualityClassifier(
                              model_path,
                              dropout        = config.dropout,
                              freeze_encoder = config.freeze_encoder,
                          ).to(config.device)

    # ------------------------------------------------------------------
    def build_dataloaders(self, train_samples, val_samples=None):
        train_ds = FactualityDataset(train_samples, self.tokenizer, self.config.max_length)

        if self.config.oversample:
            # Compute per-sample weights: inverse of class frequency
            labels = [LABEL2ID[s["label"]] for s in train_samples]
            class_counts = np.bincount(labels, minlength=NUM_LABELS)
            class_weights = 1.0 / np.maximum(class_counts, 1)
            sample_weights = [class_weights[l] for l in labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_samples),
                replacement=True,
            )
            logger.info(f"Oversampling enabled — class counts: {dict(zip(LABEL2ID.keys(), class_counts))}")
            train_dl = DataLoader(train_ds, batch_size=self.config.batch_size,
                                  sampler=sampler, num_workers=0)
        else:
            train_dl = DataLoader(train_ds, batch_size=self.config.batch_size,
                                  shuffle=True, num_workers=0)

        val_dl = None
        if val_samples:
            val_ds = FactualityDataset(val_samples, self.tokenizer, self.config.max_length)
            val_dl = DataLoader(val_ds, batch_size=self.config.batch_size,
                                shuffle=False, num_workers=0)
        return train_dl, val_dl

    # ------------------------------------------------------------------
    def train(self, train_samples: list[dict], val_samples: Optional[list[dict]] = None,
              class_weights: Optional[torch.Tensor] = None) -> dict:
        """Train the model and return a history dict with per-epoch metrics."""
        train_dl, val_dl = self.build_dataloaders(train_samples, val_samples)
        cfg              = self.config

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
        )

        total_steps   = len(train_dl) * cfg.num_epochs
        warmup_steps  = int(total_steps * cfg.warmup_ratio)
        scheduler     = self._get_scheduler(optimizer, warmup_steps, total_steps)

        # ---- Loss function ----
        if cfg.focal_loss_gamma > 0:
            loss_fn = FocalLoss(
                gamma=cfg.focal_loss_gamma,
                alpha=class_weights,
                label_smoothing=cfg.label_smoothing,
            )
            logger.info(f"Using FocalLoss: gamma={cfg.focal_loss_gamma}")
            if class_weights is not None:
                logger.info(f"  with class weights: {class_weights.tolist()}")
            if cfg.label_smoothing > 0:
                logger.info(f"  with label smoothing: {cfg.label_smoothing}")
        else:
            loss_kwargs = {}
            if class_weights is not None:
                loss_kwargs["weight"] = class_weights.to(cfg.device)
                logger.info(f"Using weighted CrossEntropyLoss: {class_weights.tolist()}")
            if cfg.label_smoothing > 0:
                loss_kwargs["label_smoothing"] = cfg.label_smoothing
                logger.info(f"Label smoothing: {cfg.label_smoothing}")
            loss_fn = nn.CrossEntropyLoss(**loss_kwargs)

        # ---- Early stopping state ----
        best_val_f1       = -1.0
        epochs_no_improve = 0
        patience          = cfg.early_stopping_patience
        if patience > 0 and val_dl:
            logger.info(f"Early stopping enabled: patience={patience} (tracking val macro-F1)")

        os.makedirs(cfg.save_dir, exist_ok=True)
        history = []

        for epoch in range(1, cfg.num_epochs + 1):
            # ---- train ----
            self.model.train()
            total_loss, correct, total = 0.0, 0, 0

            pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{cfg.num_epochs}", unit="batch")
            for batch in pbar:
                batch    = {k: v.to(cfg.device) for k, v in batch.items()}
                logits   = self.model(batch["input_ids"],
                                      batch["attention_mask"],
                                      batch["token_type_ids"])
                loss     = loss_fn(logits, batch["label"])

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item() * len(batch["label"])
                correct    += (logits.argmax(-1) == batch["label"]).sum().item()
                total      += len(batch["label"])

                pbar.set_postfix({
                    "loss": f"{total_loss / total:.4f}",
                    "acc":  f"{correct / total:.4f}",
                })

            avg_loss  = total_loss / total
            train_acc = correct / total
            log_msg   = f"Epoch {epoch}/{cfg.num_epochs}  loss={avg_loss:.4f}  train_acc={train_acc:.4f}"

            epoch_record = {
                "epoch":     epoch,
                "train_loss": round(avg_loss, 4),
                "train_acc":  round(train_acc, 4),
            }

            # ---- validate ----
            if val_dl:
                val_acc, val_f1, val_report = self.evaluate(val_dl)
                log_msg += f"  val_acc={val_acc:.4f}  val_macro_f1={val_f1:.4f}"
                epoch_record["val_acc"]      = round(val_acc, 4)
                epoch_record["val_macro_f1"] = round(val_f1, 4)

                if val_f1 > best_val_f1:
                    best_val_f1       = val_f1
                    epochs_no_improve = 0
                    self._save(epoch)
                else:
                    epochs_no_improve += 1

            history.append(epoch_record)
            logger.info(log_msg)

            # ---- early stopping check ----
            if patience > 0 and val_dl and epochs_no_improve >= patience:
                logger.info(
                    f"Early stopping triggered: no improvement for {patience} epochs. "
                    f"Best val macro-F1: {best_val_f1:.4f}"
                )
                break

        if not val_dl:          # save final model if no validation set
            self._save(cfg.num_epochs)

        return {
            "epochs_trained":  len(history),
            "final_train_loss": history[-1]["train_loss"],
            "final_train_acc":  history[-1]["train_acc"],
            "best_val_f1":      round(best_val_f1, 4) if val_dl else None,
            "history":          history,
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, dataloader) -> tuple[float, float, str]:
        """Returns (accuracy, macro_f1, classification_report_str).

        Also stores self.last_eval_dict with the structured per-class metrics
        so callers can access precision/recall/f1 per label.
        """
        self.model.eval()
        all_preds, all_labels = [], []
        cfg = self.config

        for batch in dataloader:
            batch   = {k: v.to(cfg.device) for k, v in batch.items()}
            logits  = self.model(batch["input_ids"],
                                 batch["attention_mask"],
                                 batch["token_type_ids"])
            preds   = logits.argmax(-1).cpu().numpy()
            labels  = batch["label"].cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)

        target_names = [ID2LABEL[i] for i in range(NUM_LABELS)]
        acc      = np.mean(np.array(all_preds) == np.array(all_labels))
        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        report   = classification_report(
            all_labels, all_preds,
            labels=list(range(NUM_LABELS)),
            target_names=target_names,
            zero_division=0,
        )
        self.last_eval_dict = classification_report(
            all_labels, all_preds,
            labels=list(range(NUM_LABELS)),
            target_names=target_names,
            zero_division=0,
            output_dict=True,
        )
        return float(acc), float(macro_f1), report

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, samples: list[dict]) -> list[dict]:
        dataset    = FactualityDataset(samples, self.tokenizer, self.config.max_length)
        dataloader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        self.model.eval()

        all_probs = []
        for batch in dataloader:
            batch      = {k: v.to(self.config.device) for k, v in batch.items()}
            logits     = self.model(batch["input_ids"],
                                    batch["attention_mask"],
                                    batch["token_type_ids"])
            probs      = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.extend(probs)

        results = []
        for sample, probs in zip(samples, all_probs):
            pred_id    = int(np.argmax(probs))
            results.append({
                "claim":      FactualityDataset.format_claim(sample),
                "evidence":   sample["evidence"],
                "label":      ID2LABEL[pred_id],
                "confidence": float(probs[pred_id]),
                "scores":     {ID2LABEL[i]: float(probs[i]) for i in range(NUM_LABELS)},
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