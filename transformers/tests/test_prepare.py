"""
Tests for data/prepare.py — load_and_tokenize.

load_and_tokenize downloads GoEmotions and tokenises it; downloading the
real dataset in CI would be slow and network-dependent.  These tests
patch `load_dataset` with a tiny in-memory DatasetDict and replace
`AutoTokenizer.from_pretrained` with a lightweight fake so that only the
preprocessing logic is exercised.

The key invariants checked here:
  - Each example gets a 'labels' vector of length NUM_LABELS.
  - Active label indices are set to 1.0, all others to 0.0.
  - The tokeniser is called with the correct keyword arguments.
  - The returned dataset exposes the three expected splits.
"""

from unittest.mock import patch, MagicMock

import torch
import pytest
from datasets import Dataset, DatasetDict

from config import MAX_LENGTH, NUM_LABELS


# ---------------------------------------------------------------------------
# Fake tokeniser — avoids downloading any HuggingFace model weights
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    """Minimal tokeniser stub that returns fixed-length padded sequences."""

    def __call__(self, texts, truncation=None, padding=None, max_length=None):
        n = len(texts)
        return {
            "input_ids": [[101] + [0] * (max_length - 2) + [102]] * n,
            "attention_mask": [[1] * max_length] * n,
        }


# ---------------------------------------------------------------------------
# Minimal dataset fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_dataset():
    """A three-split DatasetDict with two examples each."""
    rows = {
        "text": [
            "I am so happy today!",
            "This is terrible and sad.",
        ],
        "labels": [
            [0, 17],   # admiration (0) + joy (17)
            [3],       # annoyance (3)
        ],
    }
    split = Dataset.from_dict(rows)
    return DatasetDict({"train": split, "validation": split, "test": split})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_load_and_tokenize(fake_dataset):
    """Patch external I/O and call load_and_tokenize with distilbert."""
    with patch("data.prepare.load_dataset", return_value=fake_dataset), \
         patch("data.prepare.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()):
        from data.prepare import load_and_tokenize
        return load_and_tokenize("distilbert-base-uncased")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_returns_dataset_dict_and_tokenizer(fake_dataset):
    """load_and_tokenize must return (DatasetDict-like, tokenizer)."""
    result, tokenizer = _run_load_and_tokenize(fake_dataset)
    assert result is not None
    assert tokenizer is not None


def test_expected_splits_present(fake_dataset):
    """All three GoEmotions splits must survive tokenisation."""
    tokenized, _ = _run_load_and_tokenize(fake_dataset)
    assert "train" in tokenized
    assert "validation" in tokenized
    assert "test" in tokenized


def test_labels_length_equals_num_labels(fake_dataset):
    """Every example's label vector must have exactly NUM_LABELS entries."""
    tokenized, _ = _run_load_and_tokenize(fake_dataset)
    for example in tokenized["train"]:
        assert len(example["labels"]) == NUM_LABELS


def test_active_labels_are_one(fake_dataset):
    """Active label indices must be set to 1.0."""
    tokenized, _ = _run_load_and_tokenize(fake_dataset)
    train = tokenized["train"]

    # First example: active at 0 and 17
    labels_0 = train[0]["labels"]
    assert labels_0[0] == pytest.approx(1.0), "index 0 (admiration) should be 1.0"
    assert labels_0[17] == pytest.approx(1.0), "index 17 (joy) should be 1.0"


def test_inactive_labels_are_zero(fake_dataset):
    """Inactive positions must remain 0.0."""
    tokenized, _ = _run_load_and_tokenize(fake_dataset)
    train = tokenized["train"]

    labels_0 = train[0]["labels"]
    inactive = [i for i in range(NUM_LABELS) if i not in (0, 17)]
    for idx in inactive:
        assert labels_0[idx] == pytest.approx(0.0), f"index {idx} should be 0.0"


def test_single_label_example(fake_dataset):
    """An example with one active label should have exactly one 1.0 in its vector."""
    tokenized, _ = _run_load_and_tokenize(fake_dataset)
    train = tokenized["train"]

    labels_1 = train[1]["labels"]
    ones = sum(1 for v in labels_1 if v == pytest.approx(1.0))
    assert ones == 1
    assert labels_1[3] == pytest.approx(1.0), "index 3 (annoyance) should be 1.0"


def test_tokenizer_called_with_correct_kwargs(fake_dataset):
    """The tokeniser must receive truncation, padding, and max_length arguments."""
    # Use MagicMock so call_args is captured correctly (instance __call__
    # monkey-patching is not intercepted by Python's call machinery).
    mock_tok = MagicMock(side_effect=lambda texts, **kwargs: {
        "input_ids": [[101] + [0] * (kwargs.get("max_length", MAX_LENGTH) - 2) + [102]] * len(texts),
        "attention_mask": [[1] * kwargs.get("max_length", MAX_LENGTH)] * len(texts),
    })

    with patch("data.prepare.load_dataset", return_value=fake_dataset), \
         patch("data.prepare.AutoTokenizer.from_pretrained", return_value=mock_tok):
        from data.prepare import load_and_tokenize
        load_and_tokenize("distilbert-base-uncased")

    assert mock_tok.called, "Tokeniser was never called"
    _, kwargs = mock_tok.call_args
    assert kwargs.get("truncation") is True
    assert kwargs.get("padding") == "max_length"
    assert kwargs.get("max_length") == MAX_LENGTH


def test_output_is_torch_formatted(fake_dataset):
    """Dataset columns must be torch tensors after set_format."""
    tokenized, _ = _run_load_and_tokenize(fake_dataset)
    example = tokenized["train"][0]
    assert isinstance(example["input_ids"], torch.Tensor)
    assert isinstance(example["attention_mask"], torch.Tensor)
    assert isinstance(example["labels"], torch.Tensor)
