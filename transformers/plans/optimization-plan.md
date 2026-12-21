# Plan: Optimize Emotion Recognition Pipeline

## Context

All three models (DistilBERT, RoBERTa, BERT) have been trained with default hyperparameters and achieved similar scores (~0.44 macro F1, ~0.584 micro F1). The large gap between macro and micro F1 (~0.14) is a clear signal of class imbalance in GoEmotions — rare emotions are being under-predicted. The goal is to justify and apply targeted changes to maximize **weighted F1**, determine which model is most optimal, and build an analysis foundation to back every tuning decision.

---

## Step 1: Data Analysis Script (`analyze_data.py`)

Create a standalone script that loads GoEmotions and quantifies imbalance. This output justifies all downstream decisions.

**What it computes:**
- Label frequency (count per emotion across the training set)
- `pos_weight[i] = (N - count_i) / count_i` for each of 28 labels — the standard BCEWithLogitsLoss correction for class imbalance
- Ratio of most-to-least frequent label (expected to be large — in GoEmotions "neutral" appears ~24% of examples, "grief" <0.1%)

**Output:**
- Prints ranked emotion frequencies (most → least)
- Saves `pos_weight.json` — a dict of `{label_name: weight}` — to be loaded at train time

---

## Step 2: Metric Change — Weighted F1

**Justification:** Macro F1 treats all 28 labels equally. Weighted F1 weights each class by its sample support, giving a fairer view when frequent classes matter more than rare ones in practice. We still log macro F1 and micro F1 for comparison and research reporting.

### Changes to `train.py`:
- Add `weighted_f1` to `compute_metrics()` alongside existing metrics:
  ```python
  "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0)
  ```
- Change `metric_for_best_model="macro_f1"` → `metric_for_best_model="weighted_f1"` in `TrainingArguments`
- Change `greater_is_better=True` (should already be set or default)

### Changes to `evaluate.py`:
- Add `weighted_f1` to the metrics dict

### Changes to `tests/test_metrics.py`:
- Add tests for weighted_f1 output key and value range

---

## Step 3: Loss Weighting — pos_weight in BCEWithLogitsLoss

**Justification:** HuggingFace's `AutoModelForSequenceClassification` with `problem_type="multi_label_classification"` uses `BCEWithLogitsLoss` internally but does not expose `pos_weight`. Adding class-frequency-based `pos_weight` pushes the model to pay more gradient attention to rare emotions (e.g., grief, pride, relief) that currently score near 0 F1, dragging macro F1 down.

### Implementation — `WeightedTrainer` in `train.py`:

Subclass `Trainer` and override `compute_loss`:
```python
class WeightedTrainer(Trainer):
    def __init__(self, pos_weight: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=self.pos_weight.to(outputs.logits.device)
        )
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss
```

Load `pos_weight.json` (from Step 1) at the start of `train()` and pass it to `WeightedTrainer`.

### Changes to `config.py`:
- Add `POS_WEIGHT_PATH = "pos_weight.json"` constant

---

## Step 4: Justified Hyperparameter Experiments

Run each model in these configurations. Each is justified by the existing log data:

| Experiment | Change | Justification |
|---|---|---|
| **E0** (baseline) | Current setup (3 epochs, default LR, no pos_weight) | Already done — use existing logs |
| **E1** | + pos_weight (Step 3) + weighted F1 target | Micro/macro gap confirms imbalance |
| **E2** | E1 + 5 epochs instead of 3 | Logs show macro F1 jumped 0.10 between epoch 2→3; loss still declining — not converged |
| **E3** | E2 + LR=2e-5 for BERT/RoBERTa, LR=3e-5 for DistilBERT | Larger pretrained models are more sensitive to high LR; 2e-5 is the standard BERT fine-tune LR |

Add `--learning_rate` CLI arg to `train.py` (default `5e-5`, override per-model in experiments).

---

## Step 5: Model Comparison

After E3, produce a comparison table across all models and experiments:

Create `compare.py` that reads all `results/{model}.json` files and `logs/{model}.json` and prints:
- weighted F1, macro F1, micro F1, hamming loss per model/experiment
- Training time per model
- Winner per metric

**Decision criteria:**
- If weighted F1 spread is <1 pt → DistilBERT wins (2x faster, near-identical quality)
- If RoBERTa or BERT leads by >2 pts weighted F1 → justify the compute cost

---

## Critical Files

| File | Change |
|---|---|
| `analyze_data.py` | New — compute and save pos_weight.json |
| `config.py` | Add POS_WEIGHT_PATH, LEARNING_RATE default |
| `train.py` | Add weighted_f1 metric, WeightedTrainer, --learning_rate arg |
| `evaluate.py` | Add weighted_f1 to output metrics |
| `compare.py` | New — cross-model/experiment results table |
| `tests/test_metrics.py` | Add weighted_f1 tests |

---

## Verification

1. `python analyze_data.py` — verify pos_weight.json created, check that neutral has lowest weight, grief/pride have highest
2. `venv/bin/python -m pytest tests/ -v` — all 44 + new tests pass
3. Train one model with E1 config: `python train.py --model distilbert`
   - Confirm `weighted_f1` appears in logs
   - Confirm weighted_f1 > 0.44 (must beat macro F1 baseline to validate metric switch)
4. After all E3 runs: `python compare.py` — inspect table and pick winner
