"""
BiLSTM training script for GoEmotions multi-label emotion classification.

Usage (from repo root):
    python deep_learning/train_lstm.py

Outputs (saved to app/lstm_model/):
    lstm_model.pt   - model weights + config dict
    vocab.pkl       - word -> index mapping
"""

import os
import re
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Resolve paths
# ---------------------------------------------------------------------------
REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR    = os.path.join(REPO_ROOT, "app")
OUT_DIR    = os.path.join(APP_DIR, "lstm_model")
os.makedirs(OUT_DIR, exist_ok=True)

# Import the shared model class
sys.path.insert(0, APP_DIR)
from lstm_model import BiLSTMClassifier  # noqa: E402

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
EMBED_DIM   = 128
HIDDEN_DIM  = 256
NUM_LAYERS  = 2
DROPOUT     = 0.3
MAX_LEN     = 128
MIN_FREQ    = 2
BATCH_SIZE  = 64
NUM_EPOCHS  = 10
LR          = 1e-3
NUM_CLASSES = 28
PAD_IDX     = 0
UNK_IDX     = 1
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Preprocessing  (must match app.py clean_text exactly)
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
def build_vocab(texts: list[str], min_freq: int = MIN_FREQ) -> dict:
    counter: Counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(tokens: list[str], vocab: dict, max_len: int = MAX_LEN) -> list[int]:
    ids = [vocab.get(tok, UNK_IDX) for tok in tokens[:max_len]]
    ids += [PAD_IDX] * (max_len - len(ids))
    return ids


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class EmotionDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.X = [
            torch.tensor(encode(tokenize(t), vocab), dtype=torch.long)
            for t in texts
        ]
        self.Y = labels  # np.ndarray (N, 28)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], torch.tensor(self.Y[idx], dtype=torch.float)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = model(xb).cpu()
            all_logits.append(logits)
            all_labels.append(yb)
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs  = 1 / (1 + np.exp(-logits))
    preds  = (probs >= 0.40).astype(int)
    micro  = f1_score(labels, preds, average="micro", zero_division=0)
    macro  = f1_score(labels, preds, average="macro", zero_division=0)
    return micro, macro


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Device: {DEVICE}")

    # Load dataset
    from datasets import load_dataset  # lazy import
    print("Loading GoEmotions …")
    ds = load_dataset("go_emotions", "simplified")

    def split_data(split):
        texts  = ds[split]["text"]
        labels_raw = ds[split]["labels"]
        Y = np.zeros((len(texts), NUM_CLASSES), dtype=np.float32)
        for i, llist in enumerate(labels_raw):
            for lbl in llist:
                Y[i, lbl] = 1.0
        return texts, Y

    train_texts, train_Y = split_data("train")
    val_texts,   val_Y   = split_data("validation")
    test_texts,  test_Y  = split_data("test")

    # Build vocabulary
    print("Building vocabulary …")
    vocab = build_vocab(train_texts)
    print(f"  Vocab size: {len(vocab):,}")

    # Compute pos_weight for class imbalance (BCEWithLogitsLoss)
    pos_counts = train_Y.sum(axis=0)
    neg_counts = len(train_Y) - pos_counts
    pos_weight  = torch.tensor(neg_counts / np.maximum(pos_counts, 1), dtype=torch.float).to(DEVICE)

    # DataLoaders
    train_ds = EmotionDataset(train_texts, train_Y, vocab)
    val_ds   = EmotionDataset(val_texts,   val_Y,   vocab)
    test_ds  = EmotionDataset(test_texts,  test_Y,  vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        pad_idx=PAD_IDX,
        dropout=DROPOUT,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5, verbose=True)

    # Training loop
    best_val_micro = 0.0
    best_ckpt_path = os.path.join(OUT_DIR, "lstm_model.pt")

    print(f"\nTraining for {NUM_EPOCHS} epochs …\n{'─'*60}")
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)

        avg_loss = total_loss / len(train_ds)
        val_micro, val_macro = evaluate(model, val_loader)
        scheduler.step(1 - val_micro)

        print(f"Epoch {epoch:02d}  loss={avg_loss:.4f}  val micro-F1={val_micro:.4f}  val macro-F1={val_macro:.4f}")

        if val_micro > best_val_micro:
            best_val_micro = val_micro
            torch.save({
                "state_dict": model.state_dict(),
                "config": {
                    "vocab_size": len(vocab),
                    "embed_dim":  EMBED_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "num_layers": NUM_LAYERS,
                    "num_classes": NUM_CLASSES,
                    "pad_idx":    PAD_IDX,
                    "dropout":    DROPOUT,
                },
            }, best_ckpt_path)
            print(f"  ✓ Saved best model (val micro-F1={best_val_micro:.4f})")

    # Final test evaluation with best checkpoint
    ckpt = torch.load(best_ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    test_micro, test_macro = evaluate(model, test_loader)
    print(f"\n{'─'*60}")
    print(f"Test  micro-F1={test_micro:.4f}  macro-F1={test_macro:.4f}")

    # Save vocabulary
    vocab_path = os.path.join(OUT_DIR, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"\nSaved model  → {best_ckpt_path}")
    print(f"Saved vocab  → {vocab_path}")


if __name__ == "__main__":
    main()
