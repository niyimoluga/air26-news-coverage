#!/usr/bin/env bash
# Full computational reproduction from a clean clone.
#
# Human steps (query authoring, annotation, the pool build) are NOT part of this
# script; it assumes the tracked query and judgment files are present:
#   queries/queries.csv, queries/final_judgments.csv, queries/judgments.csv
#
# Stages that can be skipped with SKIP=... (comma-separated):
#   data (P1+P2), qrels, retrieval, rerank, metrics, stats, analysis, tune, latency
#
# Usage:
#   CACHE_DIR=~/infini-news/.cache/infini bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate air26

SKIP="${SKIP:-}"
skip() { [[ ",${SKIP}," == *",$1,"* ]]; }

run_stage() {
  local name="$1"; shift
  if skip "$name"; then
    echo "== [skip] $name"
    return
  fi
  echo "== [$name] $*"
  "$@"
}

export JOBS="${JOBS:-8}"
run_stage data bash scripts/01_preprocess.sh
run_stage data bash scripts/02_cluster.sh

run_stage qrels python -m src.eval.build_qrels --status eval
run_stage qrels python -m src.eval.build_qrels --status pilot

run_stage retrieval bash scripts/07_retrieval_full.sh --strict
run_stage rerank python -m src.rerank.apply --lam 0.0

run_stage metrics python -m src.eval.metrics --pattern "*__*.parquet" \
  --out results/metrics/reranked_metrics.csv \
  --per-query-out results/metrics/reranked_metrics_per_query.csv
run_stage metrics python -m src.eval.metrics --runs-dir results/runs_oracle \
  --pattern "*__*.parquet" --out results/metrics/oracle_metrics.csv \
  --per-query-out results/metrics/oracle_metrics_per_query.csv
run_stage metrics python -m src.eval.metrics --runs-dir results/runs_dedup \
  --pattern "*__*.parquet" --out results/metrics/dedup_metrics.csv \
  --per-query-out results/metrics/dedup_metrics_per_query.csv

run_stage stats python -m src.eval.stats
run_stage tune python -m src.rerank.tune
run_stage latency python -m src.eval.latency
run_stage analysis python -m src.eval.analysis

echo
echo "== done. Check results/metrics/reranked_metrics.csv against the committed table."
