"""
compare.py — Cross-model and cross-experiment results comparison.

Reads runs/*/results.json, prints a ranked table, and saves:
  results/summary.json     — all runs as a JSON array (machine-readable)
  results/comparison.md    — markdown table (human-readable, git-friendly)

Both files are overwritten on every run so they always reflect current state.

Usage:
    python compare.py                   # rank by weighted_f1 (default)
    python compare.py --metric macro_f1
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path


METRICS = ["weighted_f1", "macro_f1", "micro_f1", "hamming_loss"]
RESULTS_DIR = Path("results")


def load_results(runs_dir: str = "runs") -> list[dict]:
    """Load results.json from every completed run under runs/."""
    rows = []
    path = Path(runs_dir)
    if not path.exists():
        return rows
    for results_file in sorted(path.glob("*/results.json")):
        with open(results_file) as fh:
            data = json.load(fh)
        # Fallback: use directory name as experiment identifier
        data.setdefault("experiment", results_file.parent.name)
        rows.append(data)
    return rows


def load_training_times(runs_dir: str = "runs") -> dict[str, float]:
    """Extract training duration (seconds) from runs/*/log.json metadata."""
    times = {}
    path = Path(runs_dir)
    if not path.exists():
        return times
    for log_file in path.glob("*/log.json"):
        with open(log_file) as fh:
            data = json.load(fh)
        meta = data.get("meta", {})
        experiment = meta.get("experiment") or log_file.parent.name
        started = meta.get("started_at")
        finished = meta.get("finished_at")
        if started and finished:
            from datetime import datetime
            try:
                delta = datetime.fromisoformat(finished) - datetime.fromisoformat(started)
                times[experiment] = delta.total_seconds()
            except ValueError:
                pass
    return times


def build_table(rows: list[dict], rank_by: str, times: dict[str, float]) -> tuple[str, str]:
    """Return (terminal_str, markdown_str) for the results table."""
    reverse = rank_by != "hamming_loss"
    rows = sorted(rows, key=lambda r: r.get(rank_by, 0), reverse=reverse)

    verdict = ""
    if len(rows) >= 2:
        best, second = rows[0], rows[1]
        best_name = best.get("experiment") or best.get("model", "?")
        diff = abs(best.get(rank_by, 0) - second.get(rank_by, 0))
        t_best = times.get(best_name)
        t_second = times.get(second.get("experiment") or second.get("model", ""), 0)
        if diff < 0.01 and t_best and t_second and t_best < t_second:
            verdict = "Difference < 1 pt — prefer faster model."
        elif diff >= 0.02:
            verdict = "Lead ≥ 2 pts — performance gain justifies extra compute."
        else:
            verdict = "Marginal difference — consider inference speed and deployment constraints."
        verdict = f"\nBest: {best_name}  |  {rank_by} lead over #{2}: {diff:.4f}  |  {verdict}"

    # ── Terminal table ──────────────────────────────────────────────────────
    exp_w, model_w = 22, 14
    W = 115
    lines = [
        f"\n{'='*W}",
        f"  Ranking by: {rank_by}  ({'higher' if reverse else 'lower'} is better)",
        f"{'='*W}",
        (f"{'Experiment':<{exp_w}} {'Model':<{model_w}} {'LR':>8} {'Ep':>4} "
         f"{'weighted_f1':>11} {'macro_f1':>9} {'micro_f1':>9} {'hamming':>9} {'time':>8}"),
        "-" * W,
    ]
    for i, row in enumerate(rows):
        exp = row.get("experiment") or "—"
        model = (row.get("model") or "?").split("/")[-1]
        lr_str = f"{row['learning_rate']:.0e}" if row.get("learning_rate") else "—"
        ep_str = str(row["epochs"]) if row.get("epochs") else "—"
        wf1  = row.get("weighted_f1", float("nan"))
        maf1 = row.get("macro_f1",   float("nan"))
        mif1 = row.get("micro_f1",   float("nan"))
        hl   = row.get("hamming_loss", float("nan"))
        t    = times.get(exp)
        t_str = f"{t:.0f}s" if t else "—"
        marker = " *" if i == 0 else "  "
        lines.append(
            f"{marker}{exp:<{exp_w-2}} {model:<{model_w}} {lr_str:>8} {ep_str:>4} "
            f"{wf1:>11.4f} {maf1:>9.4f} {mif1:>9.4f} {hl:>9.4f} {t_str:>8}"
        )
    lines += [f"{'='*W}", verdict]
    terminal = "\n".join(lines)

    # ── Markdown table ──────────────────────────────────────────────────────
    md_lines = [
        f"# Results — ranked by {rank_by}",
        f"\n_Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}_\n",
        "| # | Experiment | Model | LR | Ep | weighted_f1 | macro_f1 | micro_f1 | hamming | time |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(rows):
        exp = row.get("experiment") or "—"
        model = (row.get("model") or "?").split("/")[-1]
        lr_str = f"{row['learning_rate']:.0e}" if row.get("learning_rate") else "—"
        ep_str = str(row["epochs"]) if row.get("epochs") else "—"
        wf1  = row.get("weighted_f1", float("nan"))
        maf1 = row.get("macro_f1",   float("nan"))
        mif1 = row.get("micro_f1",   float("nan"))
        hl   = row.get("hamming_loss", float("nan"))
        t    = times.get(exp)
        t_str = f"{t:.0f}s" if t else "—"
        marker = "\\*" if i == 0 else str(i + 1)
        md_lines.append(
            f"| {marker} | {exp} | {model} | {lr_str} | {ep_str} "
            f"| {wf1:.4f} | {maf1:.4f} | {mif1:.4f} | {hl:.4f} | {t_str} |"
        )
    if verdict:
        md_lines += ["", f"> {verdict.strip()}"]
    markdown = "\n".join(md_lines)

    return terminal, markdown, rows


def save_results(rows: list[dict], markdown: str):
    """Write summary.json and comparison.md to results/."""
    RESULTS_DIR.mkdir(exist_ok=True)

    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(rows, f, indent=2)

    md_path = RESULTS_DIR / "comparison.md"
    with open(md_path, "w") as f:
        f.write(markdown)

    print(f"\nSaved: {summary_path}  |  {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare trained model results")
    parser.add_argument("--metric", default="weighted_f1", choices=METRICS,
                        help="Metric to rank by (default: weighted_f1)")
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--no-save", action="store_true",
                        help="Print only, do not write results/ files")
    args = parser.parse_args()

    rows = load_results(args.runs_dir)
    times = load_training_times(args.runs_dir)

    if not rows:
        print("No results found in runs/. Run bash run_all.sh first.")
        return

    terminal, markdown, sorted_rows = build_table(rows, rank_by=args.metric, times=times)
    print(terminal)

    if not args.no_save:
        save_results(sorted_rows, markdown)


if __name__ == "__main__":
    main()
