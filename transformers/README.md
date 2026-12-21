# Emotion Recognition

Multi-label emotion classification across 28 emotion classes using fine-tuned transformer models (DistilBERT, RoBERTa, BERT) trained on the [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) dataset.

Live demo: [donutglaze/emotion-recognition](https://huggingface.co/spaces/donutglaze/emotion-recognition)

---

## Overview

This project trains and evaluates transformer models for multi-label emotion detection — given a piece of text, predict which of 28 emotions are expressed (e.g. joy, grief, admiration, anger). Multiple emotions can be active at once.

The pipeline covers data analysis, training with class-imbalance correction, threshold tuning, systematic experiment tracking, and a Gradio demo deployed to HuggingFace Spaces.

**Best result:** macro_f1 = 0.5252 (e6-roberta, threshold=0.80)

---

## Dataset

[GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) by Google Research — 58k Reddit comments labeled across 28 emotions + neutral. Significant class imbalance: `neutral` appears in ~24% of examples, `grief` in <0.1%.

**28 emotion classes:**
`admiration`, `amusement`, `anger`, `annoyance`, `approval`, `caring`, `confusion`, `curiosity`, `desire`, `disappointment`, `disapproval`, `disgust`, `embarrassment`, `excitement`, `fear`, `gratitude`, `grief`, `joy`, `love`, `nervousness`, `optimism`, `pride`, `realization`, `relief`, `remorse`, `sadness`, `surprise`, `neutral`

---

## Results

| Experiment | Model | Threshold | macro_f1 | weighted_f1 | micro_f1 | hamming |
|---|---|---|---|---|---|---|
| e6-roberta | roberta-base | 0.80 | **0.5252** | 0.5661 | 0.5678 | 0.0367 |
| e7-distilbert | distilbert-base-uncased | 0.70 | 0.5197 | 0.5737 | 0.5665 | 0.0392 |
| e6-distilbert | distilbert-base-uncased | 0.65 | 0.5149 | 0.5726 | 0.5622 | 0.0411 |
| e7-bert | bert-base-uncased | 0.75 | 0.5065 | 0.5704 | 0.5663 | 0.0375 |

All top results are threshold-tuned variants of e4 models (no retraining — only decision threshold adjusted from 0.5).

---

## Setup

**Requirements:** Python 3.12, CUDA-enabled GPU recommended for training.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install torch transformers datasets scikit-learn accelerate gradio
```

No `requirements.txt` for training dependencies — install state is in `venv/`. A `requirements.txt` is provided for the Gradio demo only.

---

## Running Commands

```bash
# Activate the virtual environment first
source venv/bin/activate

# Run all experiments (generates pos_weight.json automatically if missing)
bash run_all.sh

# Preview the experiment queue without running
bash run_all.sh --dry-run

# Run a specific subset of experiments
bash run_all.sh experiments/e1_*.json

# Compare results across completed experiments (ranked by macro_f1)
python compare.py --metric macro_f1

# Run tests
venv/bin/python -m pytest tests/ -v

# --- Manual / one-off commands ---

# Generate pos_weight.json (normally done automatically by run_all.sh)
python analyze_data.py

# Train a single model directly
python train.py --model distilbert --experiment my-run --learning_rate 3e-5 --epochs 5

# Evaluate a specific run
python evaluate.py --model distilbert --experiment e1-distilbert

# Sweep decision thresholds on the validation split
python sweep_threshold.py --experiment e4-distilbert
python sweep_threshold.py --experiment e4-roberta --thresholds 0.5 0.6 0.7 0.8

# Launch training in a tmux session (survives disconnection)
python launch.py distilbert
python launch.py --queue distilbert roberta bert
python launch.py --list
python launch.py --log distilbert
python launch.py --attach distilbert

# Run the Gradio demo locally
python app.py
```

---

## Project Structure

```
emotion-recognition/
├── config.py               # Central config: label list, model names, hyperparameters
├── train.py                # Training pipeline — WeightedTrainer, multi-label BCE loss
├── evaluate.py             # Inference + metrics on test/validation splits
├── analyze_data.py         # Computes class imbalance weights → pos_weight.json
├── compare.py              # Ranked results table across all completed experiments
├── sweep_threshold.py      # Validation sweep to find optimal decision threshold
├── run_experiments.py      # Orchestrates train → evaluate for experiment queue
├── run_all.sh              # Entry point: generates pos_weight.json, runs experiments
├── launch.py               # Wraps training in named tmux sessions
├── app.py                  # Gradio demo (HuggingFace Spaces)
├── requirements.txt        # Gradio demo dependencies only
├── pos_weight.json         # Per-label class imbalance weights (generated)
├── data/
│   └── prepare.py          # load_and_tokenize() — loads GoEmotions, tokenizes, multi-hots labels
├── models/
│   └── collator.py         # FloatLabelCollator — casts multi-hot labels to float32 for BCE loss
├── experiments/
│   └── e*.json             # One JSON per experiment (model, LR, epochs, threshold, description)
├── runs/
│   └── {experiment}/       # Per-run outputs: model/, checkpoints/, log.json, results.json
├── results/
│   ├── summary.json        # Latest compare.py output (machine-readable)
│   └── comparison.md       # Latest compare.py output (human-readable)
├── plans/
│   └── *.md                # Planned experiments and architectural ideas (not yet implemented)
├── tests/
│   ├── test_config.py      # Label count, model alias coverage
│   ├── test_collator.py    # FloatLabelCollator output shapes and dtypes
│   ├── test_metrics.py     # F1, hamming loss correctness
│   ├── test_prepare.py     # Tokenization output format
│   └── test_logger.py      # Log file writing
└── DECISIONS.md            # Full change log — every modification with rationale
```

---

## Module Details

### `config.py`
Single source of truth for all constants: 28 `LABEL_NAMES`, `MODEL_ALIASES` (shorthand → HF model ID), `MAX_LENGTH` (128), batch sizes, `SIGMOID_THRESHOLD` (0.5), `LEARNING_RATE`, `POS_WEIGHT_PATH`. All other modules import from here.

### `analyze_data.py`
Loads the GoEmotions training split and computes per-label class weights: `pos_weight[i] = (N - count_i) / count_i`. Saves to `pos_weight.json`. Reveals the imbalance severity — `grief` has weight ~563, `neutral` has weight ~2. Run once before training; `run_all.sh` does this automatically.

### `train.py`
Core training script. Uses `AutoModelForSequenceClassification` with `problem_type="multi_label_classification"`. If `pos_weight.json` exists, uses `WeightedTrainer` (subclass of HuggingFace `Trainer`) which overrides `compute_loss` to apply per-label `BCEWithLogitsLoss(pos_weight=...)`. Optimizes for `weighted_f1` as the best-model metric. Outputs to `runs/{experiment}/`: `model/`, `checkpoints/`, `log.json`. CLI args: `--model`, `--learning_rate`, `--epochs`, `--experiment`, `--max_weight`, `--threshold`, `--use_pos_weight`.

### `evaluate.py`
Loads a trained model and runs inference on a dataset split (default: test). Computes micro F1, macro F1, weighted F1, hamming loss. Saves to `runs/{experiment}/results.json`. Can also be used to evaluate at a custom threshold without retraining.

### `sweep_threshold.py`
Evaluates a trained model across a range of decision thresholds on the validation split. Saves per-threshold results as `val_results_{threshold}.json` and a summary as `val_sweep.json`. Used to identify the optimal threshold before committing to the test split.

### `run_experiments.py`
Reads all `experiments/*.json` files, skips any with `"skip": true` or where `runs/{name}/results.json` already exists (crash-safe resume), and runs train → evaluate for each. Prints a ranked comparison table at the end using `compare.py --metric macro_f1`.

### `data/prepare.py`
`load_and_tokenize(model_name)` — downloads GoEmotions, tokenizes with the appropriate tokenizer (max_length=128, padding), converts integer label lists to multi-hot float vectors, returns a tokenized HuggingFace dataset and the tokenizer.

### `models/collator.py`
`FloatLabelCollator` — a custom data collator that stacks input tensors and casts labels to `float32`. Required because HuggingFace's default collator does not handle multi-hot float label vectors correctly for `BCEWithLogitsLoss`.

### `compare.py`
Scans all `runs/*/results.json` files, assembles a ranked table of all metrics (macro F1, micro F1, weighted F1, hamming loss, training time). Defaults to ranking by `weighted_f1`; pass `--metric macro_f1` to rank by macro F1. Saves output to `results/summary.json` and `results/comparison.md`.

### `launch.py`
Wraps `train.py` in named `tmux` sessions so training survives terminal disconnection. Supports queuing multiple models, listing active sessions, streaming logs, and attaching to a session.

### `app.py`
Gradio Blocks demo. Loads the top 3 models (e6-roberta, e7-distilbert, e7-bert) from HuggingFace Hub on first use, caches them in memory. Provides a text input, model selector, example sentences, and a confidence bar chart of the top 8 predicted emotions. Deployed at [donutglaze/emotion-recognition](https://huggingface.co/spaces/donutglaze/emotion-recognition).

---

## Experiment System

Each experiment is a JSON file in `experiments/`:

```json
{
  "name": "e4-distilbert",
  "description": "Cap pos_weight at 10x to prevent rare labels dominating loss.",
  "model": "distilbert-base-uncased",
  "learning_rate": 5e-5,
  "epochs": 5,
  "max_weight": 10,
  "use_pos_weight": true,
  "skip": false
}
```

For threshold-tuning experiments (no retraining):
```json
{
  "name": "e6-roberta",
  "model": "roberta-base",
  "model_path": "runs/e4-roberta/model",
  "skip_train": true,
  "threshold": 0.80,
  "skip": false
}
```

Add a new JSON to queue a new experiment. Set `"skip": true` to disable without deleting. Completed runs (where `results.json` exists) are skipped automatically on re-run.

---

## Key Design Decisions

See `DECISIONS.md` for the full change log. Major decisions:

- **pos_weight capped at 10x** — uncapped weights (~560x for grief) caused over-prediction of rare labels and doubled hamming loss. Capping at 10x preserves imbalance correction without destabilizing training.
- **Threshold tuning over retraining** — raising the sigmoid threshold from 0.5 to 0.65–0.80 gave +0.026 macro_f1 for free, using existing model weights. Higher optimal thresholds for models with high baseline hamming loss (RoBERTa at 0.80).
- **macro_f1 as primary metric** — weighted_f1 flatters performance on common classes. macro_f1 weights all 28 classes equally and is a fairer signal for this imbalanced dataset.
- **Lower LR hurt** — E3 (LR=2e-5) was worse than E2 (LR=5e-5) across all models. The higher LR appears necessary for pos_weight to push rare class gradients effectively.
