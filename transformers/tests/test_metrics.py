"""
Tests for the compute_metrics function defined in train.py.

compute_metrics receives an (logits, labels) EvalPrediction tuple from the
HuggingFace Trainer and returns a dict with micro_f1, macro_f1, and
hamming_loss.  The function applies a sigmoid to logits and thresholds at
SIGMOID_THRESHOLD (0.5) to produce binary predictions.

These tests verify:
  - Correct output keys are returned.
  - Perfect predictions → micro_f1 == macro_f1 == 1.0, hamming_loss == 0.0.
  - All-wrong predictions → hamming_loss == 1.0.
  - The sigmoid + threshold boundary (logit == 0 is a positive prediction
    since sigmoid(0) == 0.5 which equals the threshold).
  - Metric values are in [0, 1].
"""

import numpy as np
import pytest

from train import compute_metrics

NUM_LABELS = 28


def make_eval_pred(logits: np.ndarray, labels: np.ndarray):
    """Wrap arrays into the (logits, labels) tuple the Trainer passes."""
    return (logits, labels)


# ---------------------------------------------------------------------------
# Helpers for synthetic data
# ---------------------------------------------------------------------------

def perfect_logits(labels: np.ndarray) -> np.ndarray:
    """Return logits that map to exactly the given binary label matrix."""
    # +10 where label is 1, -10 where label is 0 → sigmoid ≈ 1 or 0
    return np.where(labels == 1, 10.0, -10.0).astype(np.float32)


def inverted_logits(labels: np.ndarray) -> np.ndarray:
    """Return logits that predict the opposite of every label."""
    return perfect_logits(1 - labels)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_output_keys():
    """compute_metrics must return micro_f1, macro_f1, weighted_f1, and hamming_loss."""
    labels = np.zeros((4, NUM_LABELS), dtype=np.float32)
    labels[0, 0] = 1.0
    logits = perfect_logits(labels)

    result = compute_metrics(make_eval_pred(logits, labels))
    assert set(result.keys()) == {"micro_f1", "macro_f1", "weighted_f1", "hamming_loss"}


def test_perfect_predictions_give_f1_one():
    """When predictions exactly match labels, both F1 scores must be 1.0."""
    labels = np.eye(NUM_LABELS, dtype=np.float32)   # one label active per row
    logits = perfect_logits(labels)

    result = compute_metrics(make_eval_pred(logits, labels))
    assert result["micro_f1"] == pytest.approx(1.0, abs=1e-6)
    assert result["macro_f1"] == pytest.approx(1.0, abs=1e-6)


def test_perfect_predictions_give_zero_hamming_loss():
    """Perfect predictions must produce a hamming loss of 0.0."""
    labels = np.eye(NUM_LABELS, dtype=np.float32)
    logits = perfect_logits(labels)

    result = compute_metrics(make_eval_pred(logits, labels))
    assert result["hamming_loss"] == pytest.approx(0.0, abs=1e-6)


def test_all_wrong_predictions_give_hamming_loss_one():
    """Inverting every label prediction must give hamming loss of 1.0."""
    labels = np.eye(NUM_LABELS, dtype=np.float32)
    logits = inverted_logits(labels)

    result = compute_metrics(make_eval_pred(logits, labels))
    assert result["hamming_loss"] == pytest.approx(1.0, abs=1e-6)


def test_weighted_f1_in_output():
    """weighted_f1 must be present and lie in [0, 1]."""
    labels = np.eye(NUM_LABELS, dtype=np.float32)
    logits = perfect_logits(labels)
    result = compute_metrics(make_eval_pred(logits, labels))
    assert "weighted_f1" in result
    assert 0.0 <= result["weighted_f1"] <= 1.0


def test_perfect_predictions_give_weighted_f1_one():
    """Perfect predictions must yield weighted_f1 == 1.0."""
    labels = np.eye(NUM_LABELS, dtype=np.float32)
    logits = perfect_logits(labels)
    result = compute_metrics(make_eval_pred(logits, labels))
    assert result["weighted_f1"] == pytest.approx(1.0, abs=1e-6)


def test_weighted_f1_geq_macro_f1_for_imbalanced_labels():
    """
    For imbalanced data, weighted_f1 >= macro_f1 because weighted_f1 up-weights
    the common classes that the model predicts well, while macro_f1 averages
    equally including rare classes that score low.
    """
    # Common label (0) predicted correctly for all 100 examples.
    # Rare label (1) predicted wrong for the 1 example that has it.
    n = 100
    labels = np.zeros((n, NUM_LABELS), dtype=np.float32)
    labels[:, 0] = 1.0
    labels[0, 1] = 1.0

    logits = perfect_logits(labels)
    logits[0, 1] = -10.0  # wrong on rare label

    result = compute_metrics(make_eval_pred(logits, labels))
    assert result["weighted_f1"] >= result["macro_f1"]


def test_metrics_are_in_unit_interval():
    """All three metric values must lie in [0, 1]."""
    rng = np.random.default_rng(42)
    labels = (rng.random((10, NUM_LABELS)) > 0.7).astype(np.float32)
    logits = rng.standard_normal((10, NUM_LABELS)).astype(np.float32)

    result = compute_metrics(make_eval_pred(logits, labels))
    for key in ("micro_f1", "macro_f1", "hamming_loss"):
        assert 0.0 <= result[key] <= 1.0, f"{key} = {result[key]} out of [0, 1]"


def test_zero_logit_is_positive_prediction():
    """sigmoid(0) == 0.5 == SIGMOID_THRESHOLD, so logit 0 → positive (≥ threshold)."""
    # Single example, single label active at position 0
    labels = np.zeros((1, NUM_LABELS), dtype=np.float32)
    labels[0, 0] = 1.0

    # All logits = 0 → all predictions positive → correct for position 0
    logits = np.zeros((1, NUM_LABELS), dtype=np.float32)

    result = compute_metrics(make_eval_pred(logits, labels))
    # hamming loss should be (NUM_LABELS - 1) / NUM_LABELS because positions
    # 1..27 are predicted positive but are actually 0
    expected_hamming = (NUM_LABELS - 1) / NUM_LABELS
    assert result["hamming_loss"] == pytest.approx(expected_hamming, abs=1e-6)


def test_negative_logits_below_threshold():
    """Large negative logits should produce all-zero predictions."""
    labels = np.zeros((3, NUM_LABELS), dtype=np.float32)
    logits = np.full((3, NUM_LABELS), -100.0, dtype=np.float32)

    result = compute_metrics(make_eval_pred(logits, labels))
    # All-zero labels + all-zero preds → no errors → hamming_loss = 0
    assert result["hamming_loss"] == pytest.approx(0.0, abs=1e-6)


def test_micro_f1_higher_than_macro_for_imbalanced_labels():
    """
    For highly imbalanced label distributions micro_f1 is typically higher
    than macro_f1 because common classes dominate the micro average.
    This test constructs a case where that relationship must hold.
    """
    # Make one very common label (0) and one rare label (1) with many rows
    n = 100
    labels = np.zeros((n, NUM_LABELS), dtype=np.float32)
    labels[:, 0] = 1.0       # label 0 active in all rows
    labels[0, 1] = 1.0       # label 1 active in only 1 row, and predicted wrong

    logits = perfect_logits(labels)
    # Deliberately get label-1 wrong for the one example that has it
    logits[0, 1] = -10.0

    result = compute_metrics(make_eval_pred(logits, labels))
    assert result["micro_f1"] > result["macro_f1"]
