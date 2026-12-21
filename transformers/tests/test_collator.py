"""
Tests for models/collator.py — FloatLabelCollator.

FloatLabelCollator is the DataCollator passed to the HuggingFace Trainer.
It receives a list of per-example dicts (each with 'input_ids',
'attention_mask', and 'labels' as 1-D tensors) and stacks them into a
single batch dict.  The critical contract is that `labels` is cast to
float32 so BCEWithLogitsLoss can consume it directly.
"""

import torch
import pytest

from models.collator import FloatLabelCollator

NUM_LABELS = 28
SEQ_LEN = 128


def make_feature(label_indices: list[int]) -> dict:
    """Build a single tokenised example with a multi-hot label vector."""
    one_hot = [0.0] * NUM_LABELS
    for idx in label_indices:
        one_hot[idx] = 1.0
    return {
        "input_ids": torch.randint(0, 30522, (SEQ_LEN,)),
        "attention_mask": torch.ones(SEQ_LEN, dtype=torch.long),
        "labels": torch.tensor(one_hot),
    }


@pytest.fixture
def collator():
    return FloatLabelCollator()


def test_output_keys(collator):
    """Collated batch must contain exactly input_ids, attention_mask, labels."""
    features = [make_feature([0, 5]) for _ in range(4)]
    batch = collator(features)
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}


def test_batch_dimension(collator):
    """First dimension of every tensor must equal the number of examples."""
    n = 6
    features = [make_feature([i % NUM_LABELS]) for i in range(n)]
    batch = collator(features)
    assert batch["input_ids"].shape[0] == n
    assert batch["attention_mask"].shape[0] == n
    assert batch["labels"].shape[0] == n


def test_sequence_shape(collator):
    """input_ids and attention_mask must have shape (batch, SEQ_LEN)."""
    features = [make_feature([1]) for _ in range(3)]
    batch = collator(features)
    assert batch["input_ids"].shape == (3, SEQ_LEN)
    assert batch["attention_mask"].shape == (3, SEQ_LEN)


def test_labels_shape(collator):
    """labels must have shape (batch, NUM_LABELS)."""
    features = [make_feature([0, 27]) for _ in range(5)]
    batch = collator(features)
    assert batch["labels"].shape == (5, NUM_LABELS)


def test_labels_dtype_is_float32(collator):
    """labels must be float32 — required by BCEWithLogitsLoss."""
    features = [make_feature([2, 10]) for _ in range(2)]
    batch = collator(features)
    assert batch["labels"].dtype == torch.float32


def test_label_values_preserved(collator):
    """The multi-hot values must survive stacking without modification."""
    features = [make_feature([0, 27]), make_feature([5])]
    batch = collator(features)

    # First example: positions 0 and 27 should be 1.0, rest 0.0
    assert batch["labels"][0, 0].item() == pytest.approx(1.0)
    assert batch["labels"][0, 27].item() == pytest.approx(1.0)
    assert batch["labels"][0, 1].item() == pytest.approx(0.0)

    # Second example: position 5 should be 1.0, rest 0.0
    assert batch["labels"][1, 5].item() == pytest.approx(1.0)
    assert batch["labels"][1, 0].item() == pytest.approx(0.0)


def test_single_example_batch(collator):
    """Collator must handle a batch of exactly one example."""
    features = [make_feature([3])]
    batch = collator(features)
    assert batch["input_ids"].shape[0] == 1
    assert batch["labels"].shape == (1, NUM_LABELS)


def test_all_zero_labels(collator):
    """An example with no active labels should produce an all-zero label row."""
    features = [make_feature([])]
    batch = collator(features)
    assert batch["labels"].sum().item() == pytest.approx(0.0)
