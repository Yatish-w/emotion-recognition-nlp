"""
run_experiments.py — Reads experiment configs from experiments/*.json and
runs train + evaluate for each one in sorted filename order.

Usage:
    python run_experiments.py                          # run all enabled experiments
    python run_experiments.py experiments/e1_*.json   # run specific files
    python run_experiments.py --dry-run               # print queue without running

To skip an experiment without deleting the file, set "skip": true in its JSON.
To stop after a particular experiment, Ctrl-C — completed runs are already saved.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_config(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def run_cmd(cmd: list[str]) -> bool:
    """Run a command, stream output, return True if it succeeded."""
    result = subprocess.run(cmd)
    return result.returncode == 0


def run_experiment(cfg: dict) -> bool:
    name = cfg["name"]
    model = cfg["model"]
    lr = cfg.get("learning_rate", 5e-5)
    epochs = cfg.get("epochs", 3)
    max_weight = cfg.get("max_weight")          # None → uncapped
    use_pos_weight = cfg.get("use_pos_weight", True)
    skip_train = cfg.get("skip_train", False)
    threshold = cfg.get("threshold", 0.5)
    model_path = cfg.get("model_path")          # explicit path for skip_train runs

    print(f"\n{'#'*60}")
    print(f"  Experiment   : {name}")
    print(f"  Model        : {model}")
    if not skip_train:
        print(f"  LR           : {lr}")
        print(f"  Epochs       : {epochs}")
        pw_desc = "disabled" if not use_pos_weight else f"capped at {max_weight}×" if max_weight else "uncapped"
        print(f"  pos_weight   : {pw_desc}")
    else:
        print(f"  Training     : skipped (reusing {model_path or f'runs/{name}/model'})")
    print(f"  Threshold    : {threshold}")
    print(f"  Why          : {cfg.get('description', '—')}")
    print(f"{'#'*60}\n")

    # Persist the full config to the run directory so results are self-contained
    run_dir = Path(f"runs/{name}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    if not skip_train:
        # Build train command
        train_cmd = [
            sys.executable, "train.py",
            "--model", model,
            "--experiment", name,
            "--learning_rate", str(lr),
            "--epochs", str(epochs),
        ]
        if max_weight is not None:
            train_cmd += ["--max_weight", str(max_weight)]
        if not use_pos_weight:
            train_cmd.append("--no_pos_weight")

        ok = run_cmd(train_cmd)
        if not ok:
            print(f"\n[FAILED] Training failed for {name} — skipping evaluate.")
            return False

    # Evaluate
    eval_cmd = [
        sys.executable, "evaluate.py",
        "--model", model,
        "--experiment", name,
        "--threshold", str(threshold),
    ]
    if model_path:
        eval_cmd += ["--model_path", model_path]
    ok = run_cmd(eval_cmd)
    if not ok:
        print(f"\n[FAILED] Evaluation failed for {name}.")
        return False

    print(f"\n[DONE] {name} complete. Results at runs/{name}/results.json")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="Specific experiment JSON files to run (default: all in experiments/)")
    parser.add_argument("--dry-run", action="store_true", help="Print the queue without running anything")
    args = parser.parse_args()

    if args.files:
        configs = sorted(Path(f) for f in args.files)
    else:
        configs = sorted(Path("experiments").glob("*.json"))

    if not configs:
        print("No experiment files found.")
        sys.exit(1)

    # Load and filter
    queue = []
    skipped = []
    for path in configs:
        cfg = load_config(path)
        if cfg.get("skip", False):
            skipped.append((path.name, cfg.get("name", "?")))
        else:
            queue.append((path, cfg))

    print(f"\nExperiment queue ({len(queue)} to run, {len(skipped)} skipped):")
    for path, cfg in queue:
        status = "✓" if Path(f"runs/{cfg['name']}/results.json").exists() else "·"
        print(f"  [{status}] {cfg['name']}  ({cfg['model']}, lr={cfg.get('learning_rate', 5e-5)}, epochs={cfg.get('epochs', 3)})")
    if skipped:
        print(f"\nSkipped (skip=true):")
        for fname, name in skipped:
            print(f"  [-] {name}  ({fname})")

    if args.dry_run:
        print("\n[dry-run] No experiments were run.")
        return

    # Run
    results = []
    for path, cfg in queue:
        name = cfg["name"]
        if Path(f"runs/{name}/results.json").exists():
            print(f"\n[SKIP] {name} already has results — skipping. Delete runs/{name}/results.json to re-run.")
            continue
        success = run_experiment(cfg)
        results.append((name, success))

    # Summary
    print(f"\n{'='*60}")
    print("Run summary:")
    for name, ok in results:
        print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    if not results:
        print("  Nothing was run (all already complete or all skipped).")

    # Compare
    if any(ok for _, ok in results):
        print(f"\n{'='*60}")
        print("Results comparison:")
        subprocess.run([sys.executable, "compare.py", "--metric", "macro_f1"])


if __name__ == "__main__":
    main()
