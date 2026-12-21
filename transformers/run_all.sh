#!/bin/bash
# run_all.sh — Run all experiments defined in experiments/*.json
#
# Usage:
#   bash run_all.sh                          # run all enabled experiments
#   bash run_all.sh experiments/e1_*.json   # run specific experiments
#   bash run_all.sh --dry-run               # preview queue without running

set -e
source venv/bin/activate

# Generate pos_weight.json if it doesn't exist yet
if [ ! -f pos_weight.json ]; then
    echo "pos_weight.json not found — running analyze_data.py first..."
    python analyze_data.py
fi

python run_experiments.py "$@"
