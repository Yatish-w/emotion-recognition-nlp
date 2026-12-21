"""
Tests for JsonLoggerCallback defined in train.py.

JsonLoggerCallback is a HuggingFace TrainerCallback that accumulates
per-step training logs and writes them as JSON when training ends.
The output file structure is:
  {
    "meta": { "model": ..., "started_at": ..., "finished_at": ...,
              "best_metric": ..., "best_model_checkpoint": ... },
    "log":  [ {"step": N, ...metrics...}, ... ]
  }

These tests verify:
  - on_log appends an entry for each call that has logs.
  - on_log skips calls where logs is None or empty.
  - on_train_end writes valid JSON to the specified path.
  - The written JSON contains both 'meta' and 'log' top-level keys.
  - meta fields (model name, best_metric, checkpoint) are recorded correctly.
  - Log entries include the step number.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from train import JsonLoggerCallback


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_state(step: int = 10, best_metric: float = 0.42, checkpoint: str = "./ckpt"):
    """Return a minimal TrainerState-like object."""
    return SimpleNamespace(
        global_step=step,
        best_metric=best_metric,
        best_model_checkpoint=checkpoint,
    )


def make_callback(tmp_path, model_name="distilbert-base-uncased"):
    log_path = str(tmp_path / "logs" / f"{model_name}.json")
    return JsonLoggerCallback(log_path=log_path, model_name=model_name), log_path


# ---------------------------------------------------------------------------
# on_log tests
# ---------------------------------------------------------------------------

def test_on_log_appends_entry(tmp_path):
    """Each on_log call with non-empty logs must add one entry."""
    cb, _ = make_callback(tmp_path)
    state = make_state(step=100)

    cb.on_log(args=None, state=state, control=None, logs={"loss": 0.5, "learning_rate": 1e-4})
    cb.on_log(args=None, state=state, control=None, logs={"loss": 0.4, "learning_rate": 9e-5})

    assert len(cb.entries) == 2


def test_on_log_records_step(tmp_path):
    """Log entries must include the global_step from TrainerState."""
    cb, _ = make_callback(tmp_path)
    state = make_state(step=250)

    cb.on_log(args=None, state=state, control=None, logs={"loss": 0.3})
    assert cb.entries[0]["step"] == 250


def test_on_log_records_metric_values(tmp_path):
    """All keys passed in logs must appear in the appended entry."""
    cb, _ = make_callback(tmp_path)
    state = make_state(step=50)
    logs = {"loss": 0.6, "learning_rate": 2e-5, "eval_micro_f1": 0.55}

    cb.on_log(args=None, state=state, control=None, logs=logs)
    entry = cb.entries[0]

    for key, value in logs.items():
        assert key in entry
        assert entry[key] == pytest.approx(value)


def test_on_log_skips_none_logs(tmp_path):
    """on_log must not append anything when logs is None."""
    cb, _ = make_callback(tmp_path)
    cb.on_log(args=None, state=make_state(), control=None, logs=None)
    assert len(cb.entries) == 0


def test_on_log_skips_empty_logs(tmp_path):
    """on_log must not append anything when logs is an empty dict."""
    cb, _ = make_callback(tmp_path)
    cb.on_log(args=None, state=make_state(), control=None, logs={})
    assert len(cb.entries) == 0


# ---------------------------------------------------------------------------
# on_train_end tests
# ---------------------------------------------------------------------------

def test_on_train_end_creates_file(tmp_path):
    """on_train_end must write a file at the specified log_path."""
    cb, log_path = make_callback(tmp_path)
    cb.on_train_end(args=None, state=make_state(), control=None)
    assert os.path.isfile(log_path)


def test_on_train_end_writes_valid_json(tmp_path):
    """The written file must be parseable JSON."""
    cb, log_path = make_callback(tmp_path)
    cb.on_train_end(args=None, state=make_state(), control=None)

    with open(log_path) as f:
        data = json.load(f)
    assert isinstance(data, dict)


def test_on_train_end_top_level_keys(tmp_path):
    """The JSON must have 'meta' and 'log' at the top level."""
    cb, log_path = make_callback(tmp_path)
    cb.on_train_end(args=None, state=make_state(), control=None)

    with open(log_path) as f:
        data = json.load(f)
    assert "meta" in data
    assert "log" in data


def test_on_train_end_meta_contains_model_name(tmp_path):
    """meta.model must match the name passed to the constructor."""
    model_name = "roberta-base"
    cb, log_path = make_callback(tmp_path, model_name=model_name)
    cb.on_train_end(args=None, state=make_state(), control=None)

    with open(log_path) as f:
        data = json.load(f)
    assert data["meta"]["model"] == model_name


def test_on_train_end_meta_best_metric(tmp_path):
    """meta.best_metric must match the value on the TrainerState."""
    cb, log_path = make_callback(tmp_path)
    state = make_state(best_metric=0.731)
    cb.on_train_end(args=None, state=state, control=None)

    with open(log_path) as f:
        data = json.load(f)
    assert data["meta"]["best_metric"] == pytest.approx(0.731)


def test_on_train_end_meta_checkpoint(tmp_path):
    """meta.best_model_checkpoint must match the value on the TrainerState."""
    cb, log_path = make_callback(tmp_path)
    state = make_state(checkpoint="./bert-emotions/checkpoint-1000")
    cb.on_train_end(args=None, state=state, control=None)

    with open(log_path) as f:
        data = json.load(f)
    assert data["meta"]["best_model_checkpoint"] == "./bert-emotions/checkpoint-1000"


def test_on_train_end_log_contains_all_entries(tmp_path):
    """The 'log' list must contain every entry accumulated via on_log."""
    cb, log_path = make_callback(tmp_path)
    state = make_state(step=100)

    for i in range(5):
        cb.on_log(args=None, state=make_state(step=i * 100), control=None, logs={"loss": 0.5 - i * 0.05})

    cb.on_train_end(args=None, state=state, control=None)

    with open(log_path) as f:
        data = json.load(f)
    assert len(data["log"]) == 5


def test_on_train_end_creates_parent_directories(tmp_path):
    """on_train_end must create intermediate directories if they don't exist."""
    nested_path = str(tmp_path / "deep" / "nested" / "logs" / "model.json")
    cb = JsonLoggerCallback(log_path=nested_path, model_name="bert-base-uncased")
    cb.on_train_end(args=None, state=make_state(), control=None)
    assert os.path.isfile(nested_path)
