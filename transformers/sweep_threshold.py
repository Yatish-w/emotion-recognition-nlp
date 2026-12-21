"""
sweep_threshold.py — Evaluate a trained model across a range of decision thresholds
using the validation split, to find the best threshold before committing to test.

Usage:
    python sweep_threshold.py --experiment e4-distilbert
    python sweep_threshold.py --experiment e4-distilbert --thresholds 0.40 0.45 0.50 0.55 0.60 0.65
    python sweep_threshold.py --experiment e4-bert --model bert-base-uncased

Results are saved per-threshold to runs/{experiment}/val_results_{threshold:.2f}.json.
The official runs/{experiment}/results.json (test split) is never touched.
"""

import argparse
import json
from pathlib import Path

from evaluate import evaluate


def sweep(experiment: str, model_name: str, thresholds: list[float]) -> None:
    model_path = f"runs/{experiment}/model"

    print(f"\nThreshold sweep: {experiment}  ({model_name})")
    print(f"Thresholds: {thresholds}\n")

    rows = []
    for t in thresholds:
        metrics = evaluate(
            model_name=model_name,
            model_path=model_path,
            experiment=experiment,
            threshold=t,
            split="validation",
        )
        rows.append(metrics)

    # Print summary table
    print(f"\n{'='*70}")
    print(f"  Threshold sweep results — {experiment} (validation split)")
    print(f"{'='*70}")
    print(f"  {'threshold':>9}  {'macro_f1':>8}  {'micro_f1':>8}  {'weighted_f1':>11}  {'hamming':>8}")
    print(f"  {'-'*9}  {'-'*8}  {'-'*8}  {'-'*11}  {'-'*8}")
    for r in rows:
        print(
            f"  {r['threshold']:>9.2f}  {r['macro_f1']:>8.4f}  {r['micro_f1']:>8.4f}"
            f"  {r['weighted_f1']:>11.4f}  {r['hamming_loss']:>8.4f}"
        )
    print(f"{'='*70}")

    # Identify best threshold by macro_f1 + micro_f1 sum (equal weight)
    best = max(rows, key=lambda r: r["macro_f1"] + r["micro_f1"])
    print(f"\n  Best combined (macro+micro): threshold={best['threshold']:.2f}"
          f"  macro={best['macro_f1']:.4f}  micro={best['micro_f1']:.4f}"
          f"  hamming={best['hamming_loss']:.4f}")

    # Save sweep summary
    out_path = Path(f"runs/{experiment}/val_sweep.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n  Full sweep saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep decision thresholds on the validation split")
    parser.add_argument("--experiment", required=True, help="Experiment name (e.g. e4-distilbert)")
    parser.add_argument("--model", default=None,
                        help="HuggingFace model name (default: read from runs/{experiment}/config.json)")
    parser.add_argument("--thresholds", nargs="+", type=float,
                        default=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65],
                        help="List of thresholds to evaluate (default: 0.40 0.45 0.50 0.55 0.60 0.65)")
    args = parser.parse_args()

    model_name = args.model
    if model_name is None:
        config_path = Path(f"runs/{args.experiment}/config.json")
        if not config_path.exists():
            raise FileNotFoundError(f"No config.json found at {config_path}. Pass --model explicitly.")
        with open(config_path) as f:
            cfg = json.load(f)
        from config import MODEL_ALIASES
        model_name = MODEL_ALIASES.get(cfg["model"], cfg["model"])

    sweep(args.experiment, model_name, args.thresholds)
