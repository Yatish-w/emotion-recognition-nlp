"""
analyze_data.py — GoEmotions label imbalance analysis.

Loads the training split of GoEmotions, counts how often each of the 28
emotions appears, and computes the pos_weight tensor used to correct for
class imbalance in BCEWithLogitsLoss.

pos_weight[i] = (N - count_i) / count_i

  - High weight → rare emotion, gets more gradient signal during training
  - Low weight  → frequent emotion (e.g. neutral), penalised less

Saves pos_weight.json to the project root so train.py can load it.

Usage:
    python analyze_data.py
"""

import json
from collections import defaultdict

from datasets import load_dataset

from config import DATASET_NAME, DATASET_CONFIG, LABEL_NAMES, NUM_LABELS, POS_WEIGHT_PATH


def analyze():
    print("Loading GoEmotions training split...")
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    train = dataset["train"]
    N = len(train)
    print(f"Training examples: {N:,}\n")

    # Count occurrences of each label index
    counts = defaultdict(int)
    for example in train:
        for label_idx in example["labels"]:
            counts[label_idx] += 1

    # Build sorted table (most → least frequent)
    rows = []
    for i, name in enumerate(LABEL_NAMES):
        c = counts[i]
        pct = 100.0 * c / N
        pw = (N - c) / max(c, 1)   # avoid division by zero
        rows.append((c, pct, pw, name))

    rows.sort(reverse=True)

    print(f"{'Emotion':<20} {'Count':>7}  {'% examples':>10}  {'pos_weight':>10}")
    print("-" * 56)
    for c, pct, pw, name in rows:
        print(f"{name:<20} {c:>7,}  {pct:>9.2f}%  {pw:>10.2f}")

    # Imbalance ratio
    most_common_count = rows[0][0]
    least_common_count = rows[-1][0]
    print(f"\nImbalance ratio (most / least frequent): "
          f"{most_common_count / max(least_common_count, 1):.1f}x")

    # Save pos_weight as ordered list matching LABEL_NAMES index
    pw_by_index = {}
    for i, name in enumerate(LABEL_NAMES):
        c = counts[i]
        pw_by_index[name] = (N - c) / max(c, 1)

    with open(POS_WEIGHT_PATH, "w") as f:
        json.dump(pw_by_index, f, indent=2)
    print(f"\nSaved pos_weight to '{POS_WEIGHT_PATH}'")
    print("Top 5 highest weights (rarest emotions):")
    for name, w in sorted(pw_by_index.items(), key=lambda x: -x[1])[:5]:
        print(f"  {name}: {w:.2f}")
    print("Top 5 lowest weights (most frequent emotions):")
    for name, w in sorted(pw_by_index.items(), key=lambda x: x[1])[:5]:
        print(f"  {name}: {w:.2f}")


if __name__ == "__main__":
    analyze()
