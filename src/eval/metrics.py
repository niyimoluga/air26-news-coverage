"""Evaluate run files against the qrels with ir_measures.

Base relevance metrics for the main table:

    nDCG@10        classic relevance, blind to repetition
    alpha_nDCG@10  coverage of distinct stories (alpha = 0.5)
    StRecall@10    subtopic (= story) recall in the top 10

Both the qrels and the runs must use the canonical column names ir_measures
expects (``query_id``, ``doc_id``, ``relevance``/``score``); this module renames
the short ``qid`` used in the run files. Redundancy, effective sources, earliest
report and latency are computed in the P9 analysis module, not here.

Usage:
    python -m src.eval.metrics --runs-dir results/runs --qrels results/qrels/qrels_doc.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ir_measures
import pandas as pd
from ir_measures import StRecall, alpha_nDCG, nDCG

from ..data.common import resolve

MEASURES = [nDCG @ 10, alpha_nDCG @ 10, StRecall @ 10]
MEASURE_NAMES = {"nDCG@10": "nDCG@10", "alpha_nDCG@10": "a-nDCG@10", "StRecall@10": "StRecall@10"}


def load_qrels(path: str | Path) -> pd.DataFrame:
    qrels = pd.read_csv(resolve(path), dtype={"query_id": str, "doc_id": str, "iteration": str})
    required = {"query_id", "doc_id", "relevance"}
    missing = required - set(qrels.columns)
    if missing:
        raise ValueError(f"qrels missing columns {sorted(missing)}")
    return qrels


def load_run(path: str | Path) -> pd.DataFrame:
    run = pd.read_parquet(resolve(path))
    if "qid" in run.columns:
        run = run.rename(columns={"qid": "query_id"})
    missing = {"query_id", "doc_id", "score"} - set(run.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    return run[["query_id", "doc_id", "score"]]


def evaluate(
    qrels: pd.DataFrame, run: pd.DataFrame, measures=MEASURES
) -> dict[str, float]:
    result = ir_measures.calc_aggregate(measures, qrels, run)
    return {MEASURE_NAMES.get(str(k), str(k)): float(v) for k, v in result.items()}


def evaluate_per_query(
    qrels: pd.DataFrame, run: pd.DataFrame, measures=MEASURES
) -> pd.DataFrame:
    rows = [
        {"query_id": m.query_id, "measure": MEASURE_NAMES.get(str(m.measure), str(m.measure)),
         "value": float(m.value)}
        for m in ir_measures.iter_calc(measures, qrels, run)
    ]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--qrels", default="results/qrels/qrels_doc.csv")
    parser.add_argument("--out", default="results/metrics/system_metrics.csv")
    parser.add_argument("--per-query-out", default="results/metrics/system_metrics_per_query.csv")
    parser.add_argument("--pattern", default="*__none.parquet")
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    runs_dir = resolve(args.runs_dir)
    files = sorted(runs_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"no runs matching {args.pattern} in {runs_dir}")

    summary, per_query = [], []
    for path in files:
        run = load_run(path)
        system = path.name.split("__")[0]
        metrics = evaluate(qrels, run)
        summary.append({"system": system, **metrics})
        frame = evaluate_per_query(qrels, run)
        frame["system"] = system
        per_query.append(frame)
        print(f"{system:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(out, index=False)
    pd.concat(per_query, ignore_index=True).to_csv(resolve(args.per_query_out), index=False)
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
