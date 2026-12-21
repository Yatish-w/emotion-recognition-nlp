# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Mandatory: Document every change in DECISIONS.md

Any time you modify, add, or remove code in this repo — no matter how small — append an entry to `DECISIONS.md` before finishing. This is non-negotiable.

Each entry must include:
- **Date** (use today's date as the section heading)
- **Problem** — what was wrong or missing that prompted the change
- **What changed** — which files, what was added/removed/modified
- **Why** — the justification; reference data (metric numbers, log observations) where possible
- **What it replaces** — the old behavior, if applicable

Do not summarize multiple days of work into one entry. One logical change = one entry. If a change is still in progress, note it as such.

## Project Overview

PyTorch/Transformers project for multi-label emotion classification using the [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) dataset (28 emotion classes). Trains DistilBERT, RoBERTa, and BERT models via HuggingFace Transformers.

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

# Compare results across completed experiments
python compare.py                        # rank by weighted_f1 (default)
python compare.py --metric macro_f1

# Run tests
venv/bin/python -m pytest tests/ -v

# --- Manual / one-off commands ---

# Generate pos_weight.json (normally done automatically by run_all.sh)
python analyze_data.py

# Train a single model directly (outputs to runs/{experiment}/ or runs/{short_name}/)
python train.py --model distilbert --experiment my-run --learning_rate 3e-5 --epochs 5

# Evaluate a specific run
python evaluate.py --model distilbert --experiment e1-distilbert
python evaluate.py --model distilbert --model_path runs/e1-distilbert/model

# Launch training in a tmux session (survives disconnection)
python launch.py distilbert
python launch.py --queue distilbert roberta bert
python launch.py --list
python launch.py --log distilbert
python launch.py --attach distilbert
```

## Architecture

All constants and hyperparameters live in `config.py`: model names, 28 label list, batch sizes, epochs, sigmoid threshold (0.5 for multi-label), etc.

**Data analysis** (`analyze_data.py`): computes per-label frequencies and `pos_weight[i] = (N - count_i) / count_i` from the training set. Saves `pos_weight.json`. Run this once before training to enable loss weighting.

**Experiment system** (`experiments/*.json` + `run_experiments.py`): each JSON file defines one training run (model, LR, epochs, description, skip flag). `run_all.sh` delegates to `run_experiments.py` which runs train → evaluate for each, skipping any where `runs/{name}/results.json` already exists (crash-safe resume). Add a new JSON file to queue a new experiment; set `"skip": true` to disable one without deleting it.

**Training pipeline** (`train.py`):
- Loads and tokenizes GoEmotions via `data.prepare.load_and_tokenize`
- Uses a custom `FloatLabelCollator` (`models/collator.py`) — needed because GoEmotions labels are multi-hot float vectors
- Uses `AutoModelForSequenceClassification` with `problem_type="multi_label_classification"`
- If `pos_weight.json` exists, uses `WeightedTrainer` (subclass of `Trainer`) which overrides `compute_loss` to apply per-label `BCEWithLogitsLoss(pos_weight=...)` — corrects for class imbalance
- Optimizes for `weighted_f1` (fairer than macro F1 for imbalanced data); also logs micro F1, macro F1, hamming loss
- Accepts `--model`, `--learning_rate`, `--epochs`, `--experiment` CLI args
- All outputs go to `runs/{experiment}/`: `log.json`, `model/`, `checkpoints/`

**Evaluation** (`evaluate.py`): runs inference on the test split, saves results to `runs/{experiment}/results.json`. Pass `--experiment` to auto-resolve model path.

**Comparison** (`compare.py`): reads `runs/*/results.json`, prints a ranked table with experiment name, model, all metrics, and training time.

**Orchestration** (`launch.py`): wraps `train.py` in named tmux sessions for long runs that need to survive disconnection.

## Environment

- Python 3.12, virtual environment at `venv/`
- Key packages: `torch` (CUDA-enabled), `transformers` 5.x, `datasets` 4.x, `scikit-learn`, `accelerate`
- No `requirements.txt` or `pyproject.toml`; install state is captured in `venv/` only
