"""Tune the earliness weight lambda on the pilot qrels only.

Pre-registered rules (written before any evaluation number was read):

* **Grid**: ``LAMBDA_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)``.
* **Selection rule**: among the lambdas whose mean alpha-nDCG@10 over the four
  base systems stays within ``MAX_ALPHA_DROP`` of the lambda = 0 mean, pick the
  one with the highest mean ``Earliest@10``; ties go to the smaller lambda.
  Earliness is meant to surface the original report, so it is selected on
  ``Earliest@10`` and only guarded on alpha-nDCG, not tuned for it.
* **m is not tuned.** The outlet cap default is fixed at m = 2 in advance
  (allows a second angle from the same outlet while limiting a flood); m = 1
  and m = 3 are reported as an ablation. Ten pilot queries cannot support two
  tuned parameters.
* The curve is saved in full (``results/metrics/lambda_curve.csv``) for the
  write-up.

Usage:
    python -m src.eval.metrics --qrels results/qrels_pilot/qrels_doc.csv ...
    python -m src.rerank.tune
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..data.common import load_config, load_manifest, resolve, select_months
from ..eval.metrics import (
    load_docs_meta,
    load_qrels,
    load_run,
    per_query_metrics,
    summarize,
)
from .apply import load_doc_meta, prepare_candidates
from .earliness import LAMBDA_GRID, MAX_ALPHA_DROP, apply_earliness

PILOT_SYSTEMS = ("bm25", "dense", "crossencoder", "hybrid")


def select_lambda(curve: pd.DataFrame, max_alpha_drop: float = MAX_ALPHA_DROP) -> pd.Series:
    """Apply the pre-registered rule to a curve with one row per lambda."""
    base_alpha = float(curve.loc[curve["lam"] == 0.0, "a-nDCG@10"].iloc[0])
    allowed = curve[curve["a-nDCG@10"] >= base_alpha - max_alpha_drop]
    if allowed.empty:
        raise ValueError("no lambda satisfies the alpha-nDCG guard")
    best = allowed["Earliest@10"].max()
    tied = allowed[allowed["Earliest@10"] == best]
    return tied.sort_values("lam").iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--qrels", default="results/qrels_pilot/qrels_doc.csv")
    parser.add_argument("--qrels-judged", default="results/qrels_pilot/qrels_doc_judged.csv")
    parser.add_argument("--story-map", default="results/qrels_pilot/story_map.csv")
    parser.add_argument("--systems", default=",".join(PILOT_SYSTEMS))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--out", default="results/metrics/lambda_curve.csv")
    parser.add_argument("--selected-out", default="results/metrics/lambda_selected.csv")
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    docs_dir = resolve(args.docs_dir or cfg["paths"]["docs_dir"])
    runs_dir = resolve(args.runs_dir)

    qrels = load_qrels(args.qrels)
    qrels_judged = load_qrels(args.qrels_judged)
    story_map = pd.read_csv(resolve(args.story_map),
                            dtype={"qid": str, "cluster_id": str, "story_id": str})
    pilot_ids = set(qrels["query_id"].unique())
    months = sorted({c[:7] for c in qrels["iteration"].unique()})

    docs_meta, cluster_earliest = load_docs_meta(docs_dir, months)
    doc_text = load_doc_meta(docs_dir, months)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    runs = {s: load_run(runs_dir / f"{s}__none.parquet", query_ids=pilot_ids)
            for s in systems}

    curve = []
    for lam in LAMBDA_GRID:
        summaries = []
        for system, run in runs.items():
            rows = []
            for _, group in run.groupby("query_id", sort=True):
                candidates = prepare_candidates(group, doc_text, args.top_k)
                rows.append(apply_earliness(candidates, lam=lam))
            reranked = pd.concat(rows, ignore_index=True)[
                ["query_id", "doc_id", "score"]
            ]
            per_query = per_query_metrics(
                qrels, qrels_judged, reranked, docs_meta, cluster_earliest, story_map
            )
            summaries.append(summarize(per_query))
        mean = pd.DataFrame(summaries).mean(numeric_only=True)
        curve.append(
            {
                "lam": lam,
                "nDCG@10": mean["nDCG@10"],
                "a-nDCG@10": mean["a-nDCG@10"],
                "StRecall@10": mean["StRecall@10"],
                "Judged@10": mean["Judged@10"],
                "Earliest@10": mean["Earliest@10"],
                "EarliestRank": mean["EarliestRank"],
                "Redundancy@10": mean["Redundancy@10"],
                "EffectiveSources@10": mean["EffectiveSources@10"],
            }
        )
        print(
            f"lam={lam:<5} nDCG={mean['nDCG@10']:.3f}  a-nDCG={mean['a-nDCG@10']:.3f}  "
            f"Earliest@10={mean['Earliest@10']:.3f}  EarliestRank={mean['EarliestRank']:.1f}"
        )

    curve_frame = pd.DataFrame(curve)
    selected = select_lambda(curve_frame)
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    curve_frame.to_csv(out, index=False)
    pd.DataFrame([selected]).to_csv(resolve(args.selected_out), index=False)
    print(
        f"\n[selected] lam={selected['lam']} "
        f"(Earliest@10={selected['Earliest@10']:.3f}, "
        f"a-nDCG@10={selected['a-nDCG@10']:.3f}, nDCG@10={selected['nDCG@10']:.3f})"
    )
    print(f"[save] {out}")
    print(f"[save] {resolve(args.selected_out)}")


if __name__ == "__main__":
    main()
