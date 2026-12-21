"""
Tests for config.py constants and aliases.

Verifies that the configuration values are internally consistent —
e.g. that NUM_LABELS matches the actual label list length, that every
alias resolves to a known canonical model name, and that numeric
hyperparameters are in sensible ranges.
"""

import config


def test_label_count_matches_num_labels():
    """LABEL_NAMES must have exactly NUM_LABELS entries."""
    assert len(config.LABEL_NAMES) == config.NUM_LABELS


def test_label_names_are_unique():
    """Each emotion label must appear exactly once."""
    assert len(set(config.LABEL_NAMES)) == len(config.LABEL_NAMES)


def test_all_aliases_resolve_to_known_model():
    """Every MODEL_ALIASES value must be present in the MODELS list."""
    for alias, canonical in config.MODEL_ALIASES.items():
        assert canonical in config.MODELS, (
            f"Alias '{alias}' resolves to '{canonical}' which is not in MODELS"
        )


def test_sigmoid_threshold_in_valid_range():
    """SIGMOID_THRESHOLD must be a probability (0, 1)."""
    assert 0.0 < config.SIGMOID_THRESHOLD < 1.0


def test_positive_training_hyperparameters():
    """Batch sizes, epochs, warmup steps, and weight decay must be positive."""
    assert config.TRAIN_BATCH_SIZE > 0
    assert config.EVAL_BATCH_SIZE > 0
    assert config.NUM_EPOCHS > 0
    assert config.WARMUP_STEPS > 0
    assert config.WEIGHT_DECAY > 0


def test_max_length_is_positive():
    """MAX_LENGTH must be a positive integer."""
    assert isinstance(config.MAX_LENGTH, int)
    assert config.MAX_LENGTH > 0


def test_models_list_nonempty():
    """At least one model must be configured."""
    assert len(config.MODELS) > 0
