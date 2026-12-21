# Design Decisions & Change Log

Running record of every meaningful change to the pipeline, why it was made, and what it replaces.

---

## 2026-04-10 — Gradio app and requirements.txt added for HuggingFace Spaces deployment

### Problem
No user-facing interface existed to demo the trained models.

### What changed
- `app.py` (new): Gradio Blocks app with model dropdown, text input, example sentences, and a confidence bar chart output (top 8 emotions). Lazy-loads models from HF Hub on first use and caches them. Supports Enter-to-submit.
- `requirements.txt` (new): gradio, torch, transformers, numpy.

### Why
Deploying the top 3 models (e6-roberta, e7-distilbert, e7-bert) to HuggingFace Spaces for interactive demo. LABEL_NAMES inlined from config.py so app.py runs standalone outside the project.

### What it replaces
No prior demo/inference script existed.

---

## 2026-04-10 — run_experiments.py: compare.py now ranks by macro_f1

### Problem
The post-run comparison table defaulted to weighted_f1, which can flatter models that do well on common classes and obscures rare-class performance.

### What changed
- `run_experiments.py` line 160: added `"--metric", "macro_f1"` to the `compare.py` subprocess call.

### Why
macro_f1 weights all 28 emotion classes equally, making it a fairer signal for this imbalanced dataset. weighted_f1 remains available for manual comparison via `python compare.py`.

### What it replaces
Default `compare.py` invocation (ranked by weighted_f1).

---

## 2026-04-10 — E6-roberta experiment created with threshold=0.80

### Problem
E6/E7 threshold-tuning experiments existed for distilbert and bert but not roberta, leaving e4-roberta unevaluated at its optimal threshold.

### What changed
- Added `experiments/e6_roberta.json`: reuses `runs/e4-roberta/model`, `skip_train=true`, `threshold=0.80`

### Why
Val sweep (out.txt) across 0.40–0.80 showed macro_f1 and micro_f1 climbing monotonically, peaking at 0.80 (macro=0.5258, micro=0.5701, hamming=0.0365). The sweep script's combined macro+micro criterion confirms 0.80 as the peak. weighted_f1 peaked earlier at 0.60, but macro+micro is the primary selection criterion for this series.

### What it replaces
e4-roberta was previously only evaluated at the default threshold (0.5).

---

## 2026-04-10 — E7-bert threshold confirmed at 0.75

### Problem
E7-bert was a placeholder pending the extended sweep (0.65–0.80).

### What changed
- `experiments/e7_bert.json`: threshold confirmed at 0.75, `skip` flipped to false, description updated

### Why
Validation sweep peaked at 0.75 for BERT: macro_f1=0.5175, micro_f1=0.5778, hamming=0.0366. Both macro and micro decline at 0.80 — 0.75 is the true optimum. Note BERT's peak is one step higher than DistilBERT (0.75 vs 0.70), suggesting BERT's pos_weight calibration is slightly more aggressive.

### What it replaces
Placeholder threshold of 0.70; now confirmed at 0.75.

---

## 2026-04-10 — E7-distilbert threshold confirmed at 0.70

### Problem
E7-distilbert was a placeholder pending the extended sweep (0.65–0.80).

### What changed
- `experiments/e7_distilbert.json`: threshold confirmed at 0.70, `skip` flipped to false, description updated

### Why
Validation sweep peaked at 0.70 for DistilBERT: macro_f1=0.5258, micro_f1=0.5757, hamming=0.0386. Both macro and micro decline at 0.75 and 0.80 — 0.70 is the true optimum. E7-bert still pending its sweep results.

### What it replaces
Placeholder threshold of 0.70 (was a guess); now confirmed as the optimal value.

---

## 2026-04-10 — E7 configs added for extended threshold sweep

### Problem
Both E6 sweeps showed metrics still rising monotonically at 0.65 — the optimal threshold may be higher. E7 extends the search to 0.70–0.80.

### What changed
- `experiments/e7_distilbert.json` — new, placeholder threshold=0.70, skip=true pending sweep
- `experiments/e7_bert.json` — new, placeholder threshold=0.70, skip=true pending sweep

### Why
Threshold configs marked `skip=true` until the sweep results come in and thresholds are confirmed. Both reuse E4 model weights — no retraining needed.

### What it replaces
Nothing — new experiment queue entries.

---

## 2026-04-10 — E6-bert threshold set to 0.65 from validation sweep

### Problem
`e6_bert.json` was created with a placeholder threshold of 0.55 pending the validation sweep.

### What changed
- `experiments/e6_bert.json`: threshold updated from 0.55 → 0.65

### Why
Sweep on e4-bert validation split showed identical pattern to DistilBERT — all metrics improve monotonically from 0.40 to 0.65. At 0.65: macro_f1=0.5140, micro_f1=0.5722, hamming=0.0401. Note: metrics still rising at 0.65; a wider sweep may find a higher peak.

### What it replaces
Placeholder threshold of 0.55.

---

## 2026-04-10 — E6-distilbert threshold set to 0.65 from validation sweep

### Problem
`e6_distilbert.json` was created with a placeholder threshold of 0.55 pending the validation sweep.

### What changed
- `experiments/e6_distilbert.json`: threshold updated from 0.55 → 0.65

### Why
Sweep on e4-distilbert validation split showed all metrics improve monotonically from 0.40 to 0.65. At 0.65: macro_f1=0.5230, micro_f1=0.5710, hamming=0.0407 — best combined score across all thresholds tested. Note: metrics were still rising at 0.65; a wider sweep (0.70, 0.75) may find a higher peak.

### What it replaces
Placeholder threshold of 0.55.

---

## 2026-04-10 — E6: threshold tuning infrastructure and experiment configs

### Problem
E4 (capped pos_weight) has the best macro_f1 (0.4994) but high hamming loss (0.047) due to over-prediction at the default threshold of 0.5. pos_weight pushes logits toward positive for rare classes; at 0.5 many low-confidence predictions clear the bar, causing false positives. The model's representations are good — the decision boundary is wrong.

### What changed

#### 1. `evaluate.py` — `--threshold` and `--split` args
- `evaluate()` function now accepts `threshold: float` (default 0.5) and `split: str` (default `"test"`)
- `--threshold FLOAT` and `--split [test|validation]` CLI args added
- `threshold` and `split` stored in metrics dict and `results.json` for traceability
- When `split="validation"`, results saved to `val_results_{threshold:.2f}.json` (never overwrites official `results.json`)

#### 2. `run_experiments.py` — `skip_train`, `threshold`, `model_path` config fields
- Reads `skip_train` (default False) — if true, skips `train.py` and only runs `evaluate.py`
- Reads `threshold` (default 0.5) and passes as `--threshold` to `evaluate.py`
- Reads `model_path` for skip_train runs that point to a different experiment's saved model

#### 3. `sweep_threshold.py` — new validation sweep utility
Evaluates a trained model across a range of thresholds on the validation split and prints a summary table ranked by macro_f1 + micro_f1. Saves per-threshold results to `val_results_{threshold:.2f}.json` and a full sweep summary to `val_sweep.json`. Test split is never touched during the sweep.

Usage: `python sweep_threshold.py --experiment e4-distilbert`

#### 4. New experiment configs
- `experiments/e6_distilbert.json` — reuses E4-distilbert weights, `skip_train=true`, threshold=0.55 (to be updated after sweep)
- `experiments/e6_bert.json` — reuses E4-bert weights, `skip_train=true`, threshold=0.55 (to be updated after sweep)

### Why
Raising the threshold is a no-retrain fix: the model already learned good representations with pos_weight; only the decision boundary needs adjustment. Sweep on validation set avoids data leakage. Threshold chosen to maximize macro_f1 + micro_f1 (the metrics being reported) while reducing hamming below E4's 0.047.

### What it replaces
`evaluate.py` previously used `SIGMOID_THRESHOLD=0.5` hardcoded; threshold is now a runtime parameter. `run_experiments.py` previously always ran train before evaluate; `skip_train` enables eval-only runs.

### Files changed

| File | Type | Summary |
|---|---|---|
| `evaluate.py` | Modified | `--threshold`, `--split` args; threshold/split in results.json |
| `run_experiments.py` | Modified | `skip_train`, `threshold`, `model_path` config fields |
| `sweep_threshold.py` | New | Validation-split threshold sweep utility |
| `experiments/e6_distilbert.json` | New | E6 config for DistilBERT (threshold-tuned, no retrain) |
| `experiments/e6_bert.json` | New | E6 config for BERT (threshold-tuned, no retrain) |

---

## 2026-04-10 — E4 config added for RoBERTa

### Problem
E4 (capped pos_weight, max 10×) was only run on DistilBERT and BERT. RoBERTa was omitted, leaving an incomplete E4 row.

### What changed
- `experiments/e4_roberta.json` — new: RoBERTa, pos_weight capped at 10×, 5 epochs, 5e-5

### Why
Completes the E4 row so the cap-at-10x strategy can be evaluated consistently across all three architectures. RoBERTa E2 scored lowest (0.532 weighted_f1); worth checking whether capped pos_weight helps it close the gap with BERT/DistilBERT.

### What it replaces
No prior behavior changed; new experiment queue entry.

---

## 2026-04-10 — E5 configs added for BERT and RoBERTa

### Problem
E5 (no pos_weight, 5 epochs, 5e-5) was only run on DistilBERT. Without BERT and RoBERTa controls, it's not possible to determine whether the pos_weight tradeoff (better weighted/macro F1 vs. worse hamming) holds consistently across models or is DistilBERT-specific.

### What changed
- `experiments/e5_bert.json` — new: BERT, no pos_weight, 5 epochs, 5e-5
- `experiments/e5_roberta.json` — new: RoBERTa, no pos_weight, 5 epochs, 5e-5

### Why
Completing the E5 row across all three models allows a direct apples-to-apples comparison against E4 (capped pos_weight) for each architecture. Results will show whether pos_weight's macro/weighted F1 benefit is consistent or model-dependent.

### What it replaces
No prior behavior changed; these are new experiment queue entries.

---

## 2026-04-09 — E4/E5: pos_weight cap and no-weight control experiments

### Problem
All 9 E1–E3 experiments showed pos_weight is too aggressive. Hamming loss doubled (0.030 → 0.063) and micro_f1 dropped (0.584 → 0.498) across all models compared to the E0 baseline. Root cause: rare labels like grief (~200× weight) and pride (~150×) received so much gradient signal that the model over-predicted them, creating false positives that hurt precision and hamming.

### Analysis

| Experiment | weighted_f1 | micro_f1 | hamming |
|---|---|---|---|
| E0 baseline (no pos_weight, 3 ep) | ~0.584 micro, no wf1 tracked | 0.584 | 0.030 |
| E2-bert (pos_weight, 5 ep, 5e-5) | 0.545 | 0.498 | 0.063 |
| E2-distilbert (pos_weight, 5 ep, 5e-5) | 0.543 | 0.493 | 0.066 |

Best weighted_f1 is E2-bert at 0.545, but hamming loss doubled — the model is making more total wrong predictions even if it catches more rare emotions.

### Changes

#### 1. `train.py` — `--max_weight` and `--no_pos_weight` CLI args

`load_pos_weight()` now accepts a `max_weight` parameter. If set, any per-label weight above the cap is clipped to the cap value. Prints how many labels were clipped.

`train()` accepts `max_weight: float | None` and `use_pos_weight: bool`. `use_pos_weight=False` skips loading pos_weight entirely, using standard `Trainer` with unweighted BCEWithLogitsLoss.

CLI args added: `--max_weight FLOAT` and `--no_pos_weight` flag.

**Why cap at 10×?** Keeping weights at or below 10× means the rarest emotion still gets 10× the gradient signal of a common one — meaningful correction — but prevents runaway amplification. Typical BERT pos_weight recommendations for imbalanced classification cap at 5–20×.

#### 2. `run_experiments.py` — reads `max_weight` and `use_pos_weight` from config

`run_experiment()` reads `max_weight` (optional, default None) and `use_pos_weight` (optional, default true) from the experiment JSON and passes them as CLI args to `train.py`.

#### 3. `evaluate.py` — includes `max_weight` and `use_pos_weight` in `results.json`

Both fields are read from `config.json` and included in the saved metrics for full traceability.

#### 4. New experiment files

| Experiment | Config | Hypothesis |
|---|---|---|
| E4-distilbert | pos_weight capped at 10×, 5 ep, 5e-5 | Capped weights fix over-prediction while retaining imbalance correction |
| E4-bert | pos_weight capped at 10×, 5 ep, 5e-5 | Test same cap on best-performing E2 model |
| E5-distilbert | no pos_weight, 5 ep, 5e-5 | Isolates effect of more epochs from effect of loss weighting; if E5 ≈ E4 in weighted_f1, drop pos_weight |

### Decision rule after E4/E5
- If E4 hamming ≈ E0 (0.030) and weighted_f1 > E2 → cap at 10× is the right approach
- If E5 weighted_f1 ≈ E4 weighted_f1 → pos_weight adds no net value; use plain loss + more epochs
- If E4 weighted_f1 > E5 by ≥1 pt → pos_weight with cap is worth keeping

### Files changed

| File | Type | Summary |
|---|---|---|
| `train.py` | Modified | `load_pos_weight(max_weight)`, `train(max_weight, use_pos_weight)`, `--max_weight`/`--no_pos_weight` CLI args |
| `run_experiments.py` | Modified | Reads `max_weight`/`use_pos_weight` from config, passes to train.py |
| `evaluate.py` | Modified | Includes `max_weight`/`use_pos_weight` in results.json |
| `experiments/e4_distilbert.json` | New | E4 config for DistilBERT (cap=10×) |
| `experiments/e4_bert.json` | New | E4 config for BERT (cap=10×) |
| `experiments/e5_distilbert.json` | New | E5 config for DistilBERT (no pos_weight) |

---

## 2026-04-09 — Imbalance correction & metric overhaul

### Problem
All three baseline models (DistilBERT, RoBERTa, BERT) scored ~0.44 macro F1 vs ~0.584 micro F1 after 3 epochs. The ~0.14 gap between macro and micro F1 is a reliable signal of class imbalance: the model learns frequent emotions well but largely ignores rare ones (grief, pride, relief, nervousness), which drags macro F1 down.

### Changes

#### 1. `analyze_data.py` (new)
Computes per-label frequencies on the GoEmotions training set and writes `pos_weight.json`.

Formula: `pos_weight[i] = (N - count_i) / count_i`

Rare labels get a high weight (e.g. grief ≈ 200×), common labels get a low weight (neutral ≈ 3×). This file drives the weighted loss below.

**Run once before training:** `python analyze_data.py`

---

#### 2. `WeightedTrainer` in `train.py` (new class)
HuggingFace's built-in `Trainer` with `problem_type="multi_label_classification"` uses `BCEWithLogitsLoss` internally but does not expose `pos_weight`. `WeightedTrainer` subclasses `Trainer` and overrides `compute_loss` to apply the class-frequency-derived `pos_weight` tensor.

**Why not delete/resample data?** Deleting majority-class examples throws away signal. Oversampling minority classes risks overfitting on rare emotions. Loss weighting achieves the same gradient correction without touching the data.

**Fallback:** If `pos_weight.json` does not exist, training falls back to the standard unweighted `Trainer` with a warning. Run `analyze_data.py` first.

---

#### 3. Metric changed from `macro_f1` → `weighted_f1` as optimization target

| Metric | What it does | Problem |
|---|---|---|
| Micro F1 | Global TP/FP/FN across all labels | Dominated by frequent classes; rare emotions invisible |
| Macro F1 | Unweighted average per class | Treats grief (0.1% of data) equal to neutral (24%); noisy on rare classes with few samples |
| **Weighted F1** | Average per class, weighted by support | Balances class frequency fairly; reflects real-world performance |

All three metrics are still logged for full visibility. Only the checkpoint selection target changed (`metric_for_best_model = "weighted_f1"`).

---

#### 4. `--learning_rate` and `--epochs` CLI args added to `train.py`

Defaults preserved (`5e-5`, 3 epochs). Added so experiments can be run without editing config.

**Justification for planned experiments:**

| Experiment | Config | Justification |
|---|---|---|
| E0 (baseline) | LR=5e-5, 3 epochs, no pos_weight | Already done; used as reference |
| E1 | + pos_weight, weighted_f1 target | Micro/macro gap confirms imbalance |
| E2 | E1 + 5 epochs | Training logs show macro F1 jumped 0.10 between epoch 2→3; loss still declining at end of epoch 3 — model not converged |
| E3 | E2 + LR=2e-5 for BERT/RoBERTa, LR=3e-5 for DistilBERT | Standard fine-tuning LR for BERT-scale models is 1e-5–3e-5; default 5e-5 is known to cause instability on larger pretrained models |

---

#### 5. `weighted_f1` added to `evaluate.py` and `compare.py` (new)

`compare.py` reads `runs/*/results.json` and prints a ranked table. Default rank: `weighted_f1`. Use `--metric macro_f1` etc. to re-rank.

**Decision rule baked into compare.py:**
- Spread < 1 pt on weighted F1 → prefer faster model (DistilBERT is 2× faster)
- Lead ≥ 2 pts → compute cost is justified

---

### Baseline numbers (E0, for reference)

| Model | Micro F1 | Macro F1 | Hamming Loss | Train time |
|---|---|---|---|---|
| distilbert-base-uncased | 0.5843 | 0.4449 | 0.0303 | 208s |
| roberta-base | 0.5830 | 0.4456 | 0.0302 | 403s |
| bert-base-uncased | 0.5847 | 0.4371 | 0.0302 | 394s |

Weighted F1 was not tracked in E0. Will be available from E1 onward.

---

### Files changed

| File | Type | Summary |
|---|---|---|
| `analyze_data.py` | New | Label frequency analysis, pos_weight.json generation |
| `config.py` | Modified | Added `LEARNING_RATE`, `POS_WEIGHT_PATH` constants |
| `train.py` | Modified | `WeightedTrainer`, `weighted_f1` metric, `--learning_rate`/`--epochs` args |
| `evaluate.py` | Modified | Added `weighted_f1` to output metrics |
| `compare.py` | New | Cross-model results comparison table |
| `tests/test_metrics.py` | Modified | 3 new tests for `weighted_f1` |
| `plans/optimization-plan.md` | New | Full experiment plan with justifications |

---

## 2026-04-09 — Experiment runner system

### Problem
Training all three models across multiple configurations required manually editing `run_all.sh` and tracking which runs had been done. No structured way to queue, skip, or resume experiments, and all outputs landed in the same directories and overwrote each other.

### Changes

#### 1. `experiments/*.json` — one file per run
Each file defines a single training run: model, learning rate, epochs, description, and an optional `skip` flag.

```json
{
  "name": "e1-distilbert",
  "description": "why this experiment exists",
  "model": "distilbert",
  "learning_rate": 5e-5,
  "epochs": 3,
  "skip": false
}
```

The `name` field is the unique identifier — it becomes the output directory (`runs/{name}/`).

9 experiment files created covering E1–E3 for all three models. Each JSON includes its own justification in the `description` field.

---

#### 2. `runs/{name}/` — isolated output per experiment
All outputs for a run go into one directory. Nothing overwrites anything from a previous run.

```
runs/e1-distilbert/
  log.json        ← per-step training metrics + meta
  results.json    ← test set evaluation scores
  model/          ← saved weights (load with AutoModelForSequenceClassification.from_pretrained)
  checkpoints/    ← per-epoch HuggingFace checkpoints
```

`results.json` includes the `experiment` field so compare.py knows what produced it.

---

#### 3. `run_experiments.py` — the actual runner
Reads experiment JSONs, runs `train.py` then `evaluate.py` for each, prints a comparison at the end. Key behaviors:
- Skips experiments where `runs/{name}/results.json` already exists — safe to re-run after a crash
- Prints `[·]` (pending) vs `[✓]` (already done) in the queue preview
- Ctrl-C safe — completed runs are already saved

---

#### 4. `run_all.sh` — thin shell wrapper
Now just activates the venv, auto-generates `pos_weight.json` if missing, and delegates to `run_experiments.py`. Accepts the same args (specific files, `--dry-run`).

```bash
bash run_all.sh                          # run all
bash run_all.sh experiments/e1_*.json   # run just E1
bash run_all.sh --dry-run               # preview queue
```

**Why not parse JSON in bash?** Bash JSON parsing (without `jq`) is fragile. Python handles it cleanly and keeps all logic in one place.

---

#### 5. `train.py` / `evaluate.py` — `--experiment` arg added
Both scripts now accept `--experiment {name}` which routes all I/O to `runs/{name}/`. Without it, they fall back to the old `runs/{short_name}/` path so direct invocation still works.

`evaluate.py` also makes `--model_path` optional when `--experiment` is given — it defaults to `runs/{experiment}/model`.

---

#### 6. `compare.py` — reads from `runs/` instead of `results/`
Now scans `runs/*/results.json` and shows experiment name alongside model name in the table.

---

---

## 2026-04-09 — Persist comparison table to results/

### Problem
`compare.py` printed the ranked table to the terminal only — lost after the session. No way for a future Claude instance or another user to see what experiments had been run and how they compared without re-running the script.

### Changes

`compare.py` now saves two files to `results/` on every run:

- **`results/summary.json`** — all runs as a sorted JSON array. Machine-readable; easy to parse in a future script or notebook.
- **`results/comparison.md`** — markdown table with all columns (experiment, model, LR, epochs, weighted_f1, macro_f1, micro_f1, hamming, train time) plus a verdict line. Human-readable; renders in GitHub/editors.

Both are overwritten each time so they always reflect the current state of `runs/`. `run_all.sh` calls `compare.py` automatically at the end of each run, so these files are updated without any manual step.

Pass `--no-save` to print only without writing files.

### Files changed

| File | Type | Summary |
|---|---|---|
| `compare.py` | Modified | Saves `results/summary.json` and `results/comparison.md` on every run |

---

## 2026-04-09 — Full result traceability

### Problem
`log.json` and `results.json` stored metrics and timestamps but not the hyperparameters (LR, epochs) that produced them. To understand what config led to a result you had to cross-reference the experiment JSON file manually. If that file was renamed or deleted, the run had no record of how it was produced. `compare.py` also showed no LR/epochs columns, making it impossible to read the table without constant cross-referencing.

### Changes

#### 1. `run_experiments.py` — saves `runs/{name}/config.json` before training
The full experiment JSON is written to the run directory before `train.py` is called. The run directory is now self-contained: model weights, logs, results, and the config that produced them all live together.

#### 2. `train.py` — LR and epochs stored in `log.json` meta
`JsonLoggerCallback` now accepts `learning_rate` and `num_epochs` and writes them to the `meta` block of `log.json`.

#### 3. `evaluate.py` — reads `config.json`, includes LR/epochs in `results.json`
If `runs/{experiment}/config.json` exists, its `learning_rate` and `epochs` fields are included in the saved `results.json`. Standalone `--model_path` calls (no experiment) are unaffected — the fields are omitted.

#### 4. `compare.py` — LR and epochs columns added to table
The comparison table now shows `LR` and `Ep` alongside metrics so results are interpretable without opening any other file.

### Files changed

| File | Type | Summary |
|---|---|---|
| `run_experiments.py` | Modified | Saves `runs/{name}/config.json` before each run |
| `train.py` | Modified | Stores `learning_rate` and `num_epochs` in `log.json` meta |
| `evaluate.py` | Modified | Reads config, includes LR/epochs in `results.json` |
| `compare.py` | Modified | Added LR and Ep columns to comparison table |

---

### Files changed

| File | Type | Summary |
|---|---|---|
| `experiments/e1_distilbert.json` | New | E1 config for DistilBERT |
| `experiments/e1_roberta.json` | New | E1 config for RoBERTa |
| `experiments/e1_bert.json` | New | E1 config for BERT |
| `experiments/e2_*.json` | New | E2 configs (5 epochs) for all three models |
| `experiments/e3_*.json` | New | E3 configs (lower LR) for all three models |
| `run_experiments.py` | New | Experiment queue runner |
| `run_all.sh` | Modified | Now delegates to run_experiments.py |
| `train.py` | Modified | `--experiment` arg, outputs to `runs/{name}/` |
| `evaluate.py` | Modified | `--experiment` arg, results to `runs/{name}/results.json` |
| `compare.py` | Modified | Reads from `runs/*/results.json`, shows experiment column |
