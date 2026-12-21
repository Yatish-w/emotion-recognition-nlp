import argparse
import gc
import json
import os

import numpy as np
import torch
from sklearn.metrics import f1_score, hamming_loss
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

from config import EVAL_BATCH_SIZE, SIGMOID_THRESHOLD
from data.prepare import load_and_tokenize
from models.collator import FloatLabelCollator


def evaluate(
    model_name: str,
    model_path: str,
    experiment: str | None = None,
    threshold: float = SIGMOID_THRESHOLD,
    split: str = "test",
) -> dict:
    print(f"\n{'='*60}")
    print(f"Experiment: {experiment or '(none)'}")
    print(f"Evaluating: {model_name}  |  split={split}  |  threshold={threshold}")
    print(f"Checkpoint: {model_path}")
    print(f"{'='*60}")

    tokenized, _ = load_and_tokenize(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    model.to(device)

    loader = DataLoader(
        tokenized[split],
        batch_size=EVAL_BATCH_SIZE,
        collate_fn=FloatLabelCollator(),
    )

    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))
            preds = (probs >= threshold).astype(int)

            all_preds.append(preds)
            all_labels.append(labels.numpy().astype(int))

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    # Load config saved by run_experiments.py if available, for full traceability
    config = {}
    if experiment:
        config_path = f"runs/{experiment}/config.json"
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f)

    metrics = {
        "experiment": experiment,
        "model": model_name,
        "split": split,
        "threshold": threshold,
        "learning_rate": config.get("learning_rate"),
        "epochs": config.get("epochs"),
        "max_weight": config.get("max_weight"),
        "use_pos_weight": config.get("use_pos_weight", True) if config else True,
        "micro_f1": f1_score(all_labels, all_preds, average="micro", zero_division=0),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "hamming_loss": hamming_loss(all_labels, all_preds),
    }

    print(f"\nMicro F1:     {metrics['micro_f1']:.4f}")
    print(f"Macro F1:     {metrics['macro_f1']:.4f}")
    print(f"Weighted F1:  {metrics['weighted_f1']:.4f}")
    print(f"Hamming Loss: {metrics['hamming_loss']:.4f}")

    if experiment:
        out_dir = f"runs/{experiment}"
    else:
        out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    if split == "test":
        filename = "results.json"
    else:
        filename = f"val_results_{threshold:.2f}.json"
    out_path = os.path.join(out_dir, filename)

    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to {out_path}")

    del model
    torch.cuda.empty_cache()
    gc.collect()

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained GoEmotions model on the test set")
    parser.add_argument("--model", required=True, help="HuggingFace model name or alias")
    parser.add_argument("--experiment", default=None,
                        help="Experiment name — loads model from runs/{experiment}/model and saves results there")
    parser.add_argument("--model_path", default=None,
                        help="Path to saved model directory (overrides --experiment default)")
    parser.add_argument("--threshold", type=float, default=SIGMOID_THRESHOLD,
                        help=f"Sigmoid decision threshold (default: {SIGMOID_THRESHOLD})")
    parser.add_argument("--split", choices=["test", "validation"], default="test",
                        help="Dataset split to evaluate on (default: test)")
    args = parser.parse_args()

    from config import MODEL_ALIASES
    model_name = MODEL_ALIASES.get(args.model, args.model)

    if args.model_path:
        model_path = args.model_path
    elif args.experiment:
        model_path = f"runs/{args.experiment}/model"
    else:
        parser.error("Provide --model_path or --experiment")

    evaluate(model_name, model_path, experiment=args.experiment, threshold=args.threshold, split=args.split)
