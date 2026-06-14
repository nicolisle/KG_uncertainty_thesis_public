"""
append_embeddings.py

Appends the BERT [CLS] embedding of each evidence sentence to the JSON
produced by annotate_certainty.py.  The factuality / polarity scores are
already present — this script only adds the embedding.

Every evidence sentence gains one new field:

    "cls_embedding": [float, float, ...]   # 768 values for PubMedBERT

Two modes:

  Fine-tuned (default): loads your trained checkpoint and extracts the [CLS]
  representation from the shared encoder before the classification heads.
  The embedding encodes whatever the model learned about factuality, polarity,
  and certainty in your domain.

  Base model (--base-model): loads the raw pretrained weights directly from
  HuggingFace — no fine-tuning, no checkpoint required.  Use this to compare
  generic PubMedBERT representations against your domain-tuned ones.

Usage:
    # Fine-tuned checkpoint (default)
    python append_embeddings.py \\
        --input      ikraph_factuality.json \\
        --checkpoint checkpoints/pubmedbert_epoch4.pt \\
        --model      pubmedbert \\
        --output     ikraph_with_embeddings.json

    # Base pretrained model (no checkpoint needed)
    python append_embeddings.py \\
        --input      ikraph_factuality.json \\
        --base-model pubmedbert \\
        --output     ikraph_with_embeddings_base.json

Optional:
    --batch-size N     inference batch size (default 32)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, str(Path(__file__).parent))
from factuality_classifier import (
    TrainingConfig,
    MultitaskTrainer,
    MultitaskDataset,
    MODEL_REGISTRY,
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
            dropout    = saved.get("dropout", 0.2),
            device     = device,
        )
    print("  No config.json found — using defaults")
    return TrainingConfig(model_name=model_arg, device=device)


def build_samples(relations: list[dict]) -> list[tuple[int, int, int, dict]]:
    """Flatten every evidence sentence into (r_idx, a_idx, s_idx, sample)."""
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


def _progress(iterable, **kwargs):
    """Wrap iterable with tqdm if available, otherwise return as-is."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kwargs)
    except ImportError:
        print("  (install tqdm for a progress bar:  pip install tqdm)")
        return iterable


# ---------------------------------------------------------------------------
# Embedding extraction — fine-tuned checkpoint
# ---------------------------------------------------------------------------

def extract_embeddings_finetuned(trainer: MultitaskTrainer,
                                  samples: list[dict],
                                  batch_size: int) -> np.ndarray:
    """Extract [CLS] embeddings using the fine-tuned checkpoint.

    Calls trainer.model.encoder() directly, bypassing the classification
    heads, to capture cls_repr before it branches into factuality / polarity.
    """
    dataset    = MultitaskDataset(samples, trainer.tokenizer,
                                  trainer.config.max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    trainer.model.eval()
    all_embeddings = []

    with torch.no_grad():
        for batch in _progress(dataloader, desc="Embedding", unit="batch"):
            batch = {k: v.to(trainer.config.device) for k, v in batch.items()}
            outputs = trainer.model.encoder(
                input_ids      = batch["input_ids"],
                attention_mask = batch["attention_mask"],
                token_type_ids = batch["token_type_ids"],
            )
            cls_repr = outputs.last_hidden_state[:, 0, :]   # (batch, hidden)
            all_embeddings.append(cls_repr.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Embedding extraction — base pretrained model (no fine-tuning)
# ---------------------------------------------------------------------------

class _SentenceDataset(Dataset):
    """Minimal dataset: tokenise raw sentences for base-model inference.

    For the base model we don't have the claim/entity framing that
    MultitaskDataset uses, so we encode the evidence sentence on its own.
    """
    def __init__(self, sentences: list[str], tokenizer, max_length: int = 256):
        self.sentences  = sentences
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.sentences[idx],
            max_length  = self.max_length,
            padding     = "max_length",
            truncation  = True,
            return_tensors = "pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


def extract_embeddings_base(model_key: str, samples: list[dict],
                             batch_size: int, device: str) -> np.ndarray:
    """Extract [CLS] embeddings using the raw pretrained weights.

    Loads the base model directly from HuggingFace — no fine-tuning applied.
    The sentences are encoded without the claim/entity prefix since the base
    model has no notion of the classification task framing.
    """
    hf_name   = MODEL_REGISTRY[model_key]
    print(f"  Loading base model from HuggingFace: {hf_name}")
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    model     = AutoModel.from_pretrained(hf_name).to(device)
    model.eval()

    hidden_size = model.config.hidden_size
    print(f"  Hidden size: {hidden_size}")

    sentences  = [s["evidence"] for s in samples]
    dataset    = _SentenceDataset(sentences, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_embeddings = []
    with torch.no_grad():
        for batch in _progress(dataloader, desc="Embedding", unit="batch"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs  = model(**batch)
            cls_repr = outputs.last_hidden_state[:, 0, :]   # (batch, hidden)
            all_embeddings.append(cls_repr.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Append BERT [CLS] embeddings to evidence sentences.")

    parser.add_argument("--input",      required=True,
                        help="JSON annotated with factuality/polarity "
                             "(output of annotate_certainty.py)")
    parser.add_argument("--output",     required=True,
                        help="Output JSON path")
    parser.add_argument("--batch-size", type=int, default=32)

    # Mutually exclusive: fine-tuned checkpoint vs base model
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint",
                      help="Path to fine-tuned .pt checkpoint  "
                           "(requires --model)")
    mode.add_argument("--base-model",
                      choices=list(MODEL_REGISTRY.keys()),
                      help="Use raw pretrained weights from HuggingFace — "
                           "no checkpoint needed.  "
                           f"Choices: {list(MODEL_REGISTRY.keys())}")

    parser.add_argument("--model",
                        choices=list(MODEL_REGISTRY.keys()),
                        help="Model variant — required when using --checkpoint")
    args = parser.parse_args()

    if args.checkpoint and not args.model:
        parser.error("--model is required when using --checkpoint")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Load data ────────────────────────────────────────────────────────────
    print(f"\nLoading {args.input} …")
    with open(args.input, encoding="utf-8") as f:
        relations = json.load(f)
    print(f"  {len(relations):,} relations loaded")

    flat_index  = build_samples(relations)
    n_sentences = len(flat_index)
    print(f"  {n_sentences:,} evidence sentences to embed")

    if n_sentences == 0:
        print("No evidence sentences found — writing unchanged output.")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(relations, f, ensure_ascii=False, indent=2)
        return

    samples = [entry[3] for entry in flat_index]

    # ── Extract embeddings ───────────────────────────────────────────────────
    if args.base_model:
        print(f"\nMode: base pretrained model ({args.base_model})")
        embeddings = extract_embeddings_base(
            args.base_model, samples, args.batch_size, device)
    else:
        print(f"\nMode: fine-tuned checkpoint ({args.checkpoint})")
        config  = load_config(args.checkpoint, args.model, device)
        trainer = MultitaskTrainer(config)
        trainer.load(args.checkpoint)
        hidden_size = trainer.model.encoder.config.hidden_size
        print(f"  Encoder hidden size: {hidden_size}")
        embeddings = extract_embeddings_finetuned(
            trainer, samples, args.batch_size)

    print(f"  Embedding matrix: {embeddings.shape}")

    # ── Write embeddings back into the relation tree ─────────────────────────
    for (r_idx, a_idx, s_idx, _), emb in zip(flat_index, embeddings):
        ev = relations[r_idx]["articles"][a_idx]["evidence_sentences"][s_idx]
        ev["cls_embedding"] = emb.tolist()

    # ── Save ─────────────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting output to {output_path} …")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(relations, f, ensure_ascii=False, indent=2)

    size_mb = output_path.stat().st_size / 1_048_576
    print("\n=== Summary ===")
    print(f"  Relations          : {len(relations):>8,}")
    print(f"  Sentences embedded : {n_sentences:>8,}")
    print(f"  Embedding dim      : {embeddings.shape[1]:>8,}")
    print(f"  Output size        : {size_mb:>7.1f} MB")
    print(f"  Output             : {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()