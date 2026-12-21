# Plan: Hierarchical Multi-Task Learning via Emotion Group Auxiliary Loss

**Status: NOT IMPLEMENTED**

---

## Hypothesis

Rare emotion labels (e.g. `grief`, `remorse`, `nervousness`) lack enough training examples for strong signal. They share semantic space with more common labels in the same cluster. Adding an auxiliary coarse-grained classification head forces the shared encoder to learn cluster-level representations, letting rare labels borrow strength from their group.

---

## Proposed Emotion Group Mapping

Based on the GoEmotions paper taxonomy and `config.py` label list:

| Group | Labels |
|---|---|
| Sadness | sadness, grief, disappointment, remorse |
| Joy | joy, amusement, excitement, optimism, pride, relief |
| Anger | anger, annoyance, disapproval, disgust |
| Fear | fear, nervousness |
| Surprise | surprise, realization, confusion |
| Social+ | admiration, approval, gratitude, love, caring |
| Other | curiosity, desire, embarrassment, neutral |

---

## Architecture

- One shared encoder (distilbert/roberta/bert — run against e7-distilbert as baseline)
- Two classification heads:
  - Fine-grained head: 28 labels (existing)
  - Coarse head: 7 groups (new auxiliary head)
- Combined loss: `loss = fine_loss + alpha * coarse_loss`
  - Start `alpha=0.3`, treat as a tunable hyperparameter
- Coarse labels derived automatically from fine-grained labels at training time — no new annotation needed

---

## Implementation Plan

1. **`config.py`** — add `EMOTION_GROUPS` dict mapping group name → list of label names
2. **`models/hierarchical.py`** — new `HierarchicalModel` class wrapping `AutoModel` with two linear heads (fine + coarse)
3. **`models/collator.py`** — extend `FloatLabelCollator` to also compute and return coarse group labels from fine labels
4. **`train.py`** — add `--hierarchical` flag; wire up new model and collator when set; pass `alpha` as a CLI arg
5. **`WeightedTrainer.compute_loss`** — compute both losses and sum when in hierarchical mode
6. **New experiment JSONs** — add after training is validated; compare against e7-distilbert baseline

Evaluation is unchanged — only the fine-grained head is used at inference.

---

## Caveats

- Transformers may already implicitly learn emotion clusters — auxiliary loss may add little
- Alpha hyperparameter adds another tuning dimension
- Adds complexity to training loop and model class
- Gain is not guaranteed; must beat macro_f1=0.5197 (e7-distilbert) to justify the complexity
