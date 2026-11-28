#!/usr/bin/env bash
# Final: validate the evaluation judgments and compute Cohen's kappa.
set -euo pipefail
cd "$(dirname "$0")/.."

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate air26

python -m src.queries.validate_judgments \
  --candidates queries/candidates_final.csv \
  --judgments queries/final_judgments.csv \
  --require-complete

python -m src.queries.validate_judgments \
  --candidates queries/candidates_final.csv \
  --judgments queries/final_judgments_double.csv

python -m src.queries.kappa \
  --judgments queries/final_judgments.csv \
  --double queries/final_judgments_double.csv \
  --out results/metrics/final_kappa.csv
