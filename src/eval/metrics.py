"""Evaluate base and reranked runs against the qrels.

Relevance and coverage (ir_measures, computed on the binary qrels):

    nDCG@10        classic relevance, blind to repetition
    alpha_nDCG@10  coverage of distinct stories (alpha = 0.5)
    StRecall@10    subtopic (= story) recall in the top 10
    Judged@10      share of top-10 documents whose cluster was judged
                   (uses qrels_doc_judged.csv; low values mean the reranker
                   pulled unjudged documents into the top 10)

Computed here, because they need document metadata:

    Redundancy@10         1 - distinct stories in top-10 / 10
    EffectiveSources@10   exp(entropy) over hostnames in the top 10
    Earliest@10           1 if the earliest relevant story is in the top 10
    EarliestRank          rank of that story, NaN when absent

Both the qrels and the runs must use canonical ir_measures columns
(``query_id``, ``doc_id``, ``relevance``/``score``); this module renames the
short ``qid`` used in the run files. Runs are restricted to the qrels queries,
so pilot queries never leak into the evaluation numbers.

Usage:
    python -m src.eval.metrics --pattern "*__none.parquet"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ir_measures
import numpy as np
import pandas as pd
from ir_measures import StRecall, alpha_nDCG, nDCG

from ..data.common import resolve

K = 10
MEASURES = [nDCG @ K, alpha_nDCG @ K, StRecall @ K]
MEASURE_NAMES = {
    "nDCG@10": "nDCG@10",
    "alpha_nDCG@10": "a-nDCG@10",
    "StRecall@10": "StRecall@10",
    "Judged@10": "Judged@10",
}
SUMMARY_COLUMNS = ["nDCG@10", "a-nDCG@10", "StRecall@10", "Judged@10",
                   "Redundancy@10", "EffectiveSources@10", "Earliest@10",
                   "EarliestRank"]


def load_qrels(path: str | Path) -> pd.DataFrame:
    qrels = pd.read_csv(
        resolve(path), dtype={"query_id": str, "doc_id": str, "iteration": str}
    )
    missing = {"query_id", "doc_id", "relevance"} - set(qrels.columns)
    if missing:
        raise ValueError(f"qrels missing columns {sorted(missing)}")
    return qrels


def load_run(path: str | Path, query_ids: set[str] | None = None) -> pd.DataFrame:
    run = pd.read_parquet(resolve(path))
    if "qid" in run.columns:
        run = run.rename(columns={"qid": "query_id"})
    missing = {"query_id", "doc_id", "score"} - set(run.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    if query_ids is not None:
        run = run[run["query_id"].isin(query_ids)]
    return run[["query_id", "doc_id", "score"] + (["rank"] if "rank" in run.columns else [])]


def load_docs_meta(docs_dir: Path, months: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    docs_frames, cluster_frames = [], []
    for month in months:
        docs_frames.append(
            pd.read_parquet(docs_dir / f"docs_{month}.parquet",
                            columns=["doc_id", "cluster_id", "host"])
        )
        cluster_frames.append(
            pd.read_parquet(docs_dir / f"clusters_{month}.parquet",
                            columns=["cluster_id", "earliest_publish", "earliest_warc"])
        )
    docs = pd.concat(docs_frames, ignore_index=True)
    clusters = pd.concat(cluster_frames, ignore_index=True)
    publish = pd.to_datetime(clusters["earliest_publish"], utc=True, errors="coerce")
    warc = pd.to_datetime(clusters["earliest_warc"], utc=True, errors="coerce")
    clusters["earliest"] = publish.fillna(warc)
    return docs, clusters.set_index("cluster_id")["earliest"]


def _effective_sources(hosts: list[str]) -> float:
    if not hosts:
        return 0.0
    counts = pd.Series(hosts).value_counts(normalize=True)
    return float(np.exp(-(counts * np.log(counts)).sum()))


def _ir_measures_per_query(
    qrels: pd.DataFrame, run: pd.DataFrame
) -> pd.DataFrame:
    rows = [
        {
            "query_id": metric.query_id,
            "measure": MEASURE_NAMES.get(str(metric.measure), str(metric.measure)),
            "value": float(metric.value),
        }
        for metric in ir_measures.iter_calc(MEASURES, qrels, run)
    ]
    frame = pd.DataFrame(rows)
    return frame.pivot_table(index="query_id", columns="measure", values="value")


def per_query_metrics(
    qrels: pd.DataFrame,
    qrels_judged: pd.DataFrame,
    run: pd.DataFrame,
    docs: pd.DataFrame,
    cluster_earliest: pd.Series,
    story_map: pd.DataFrame,
) -> pd.DataFrame:
    query_ids = set(qrels["query_id"].unique())
    run = run.reset_index(drop=True)
    run = run[run["query_id"].isin(query_ids)].copy()
    if "rank" not in run.columns:
        run = run.sort_values(["query_id", "score"], ascending=[True, False])
        run["rank"] = run.groupby("query_id").cumcount() + 1

    ir = _ir_measures_per_query(qrels, run)

    judged_docs = qrels_judged.groupby("query_id")["doc_id"].apply(set).to_dict()
    doc_meta = docs.set_index("doc_id")[["cluster_id", "host"]]
    smap = story_map[["qid", "cluster_id", "story_id", "story_grade"]]

    rows = []
    for qid, group in run.groupby("query_id", sort=True):
        top = group.nsmallest(K, "rank")
        clusters = [doc_meta["cluster_id"].get(d) for d in top["doc_id"]]
        hosts = [doc_meta["host"].get(d, "") for d in top["doc_id"]]

        query_map = smap[smap["qid"] == qid]
        cluster_to_story = dict(zip(query_map["cluster_id"], query_map["story_id"]))
        stories = [cluster_to_story.get(c, c) for c in clusters]

        redundancy = 1.0 - (len(set(stories)) / len(top)) if len(top) else np.nan
        effective = _effective_sources(hosts)
        judged = (
            float(np.mean([d in judged_docs.get(qid, set()) for d in top["doc_id"]]))
            if len(top)
            else np.nan
        )

        # earliest relevant story: min date over the clusters of each story
        relevant = query_map[query_map["story_grade"] >= 2]
        story_dates: dict[str, pd.Timestamp] = {}
        for row in relevant.itertuples(index=False):
            date = cluster_earliest.get(row.cluster_id)
            if pd.isna(date):
                continue
            current = story_dates.get(row.story_id)
            story_dates[row.story_id] = date if current is None else min(current, date)
        earliest_at_10, earliest_rank = np.nan, np.nan
        if story_dates:
            target = min(story_dates, key=story_dates.get)
            ranks = [int(r) for s, r in zip(stories, top["rank"]) if s == target]
            earliest_at_10 = float(bool(ranks))
            earliest_rank = float(min(ranks)) if ranks else float("nan")

        rows.append(
            {
                "query_id": qid,
                "Redundancy@10": redundancy,
                "EffectiveSources@10": effective,
                "Judged@10": judged,
                "Earliest@10": earliest_at_10,
                "EarliestRank": earliest_rank,
            }
        )

    custom = pd.DataFrame(rows).set_index("query_id")
    out = ir.join(custom, how="left")
    for column in SUMMARY_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan
    return out.reset_index()[["query_id"] + SUMMARY_COLUMNS]


def summarize(per_query: pd.DataFrame) -> dict:
    summary = {column: float(per_query[column].mean()) for column in SUMMARY_COLUMNS
               if column != "EarliestRank"}
    summary["EarliestRank"] = float(per_query["EarliestRank"].median())
    summary["n_queries"] = int(per_query["query_id"].nunique())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--pattern", default="*__none.parquet")
    parser.add_argument("--qrels", default="results/qrels/qrels_doc.csv")
    parser.add_argument("--qrels-judged", default="results/qrels/qrels_doc_judged.csv")
    parser.add_argument("--story-map", default="results/qrels/story_map.csv")
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--out", default="results/metrics/system_metrics.csv")
    parser.add_argument("--per-query-out", default="results/metrics/system_metrics_per_query.csv")
    parser.add_argument("--core-min-stories", type=int, default=3,
                        help="coverage metrics are reported on the queries with at "
                             "least this many relevant stories ('core' subset)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    from ..data.common import load_config

    cfg = load_config(args.config)
    docs_dir = resolve(args.docs_dir or cfg["paths"]["docs_dir"])

    qrels = load_qrels(args.qrels)
    qrels_judged = load_qrels(args.qrels_judged)
    story_map = pd.read_csv(resolve(args.story_map),
                            dtype={"qid": str, "cluster_id": str, "story_id": str})
    query_ids = set(qrels["query_id"].unique())
    months = sorted({c[:7] for c in qrels["iteration"].unique()})
    docs, cluster_earliest = load_docs_meta(docs_dir, months)

    runs_dir = resolve(args.runs_dir)
    files = sorted(runs_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"no runs matching {args.pattern} in {runs_dir}")

    stories_per_query = qrels.groupby("query_id")["iteration"].nunique()
    core_ids = set(stories_per_query[stories_per_query >= args.core_min_stories].index)
    print(f"[subsets] all={len(query_ids)}  core(>={args.core_min_stories} stories)={len(core_ids)}")

    summary_rows, per_query_rows = [], []
    for path in files:
        run = load_run(path, query_ids=query_ids)
        per_query = per_query_metrics(
            qrels, qrels_judged, run, docs, cluster_earliest, story_map
        )
        system = path.name.split("__")[0]
        method = path.stem.split("__")[1]
        for subset, ids in (("all", None), ("core", core_ids)):
            frame = per_query if ids is None else per_query[per_query["query_id"].isin(ids)]
            summary = {"system": system, "method": method, "subset": subset,
                       **summarize(frame)}
            summary_rows.append(summary)
            print(
                f"{system:14s} {method:14s} {subset:4s} n={summary['n_queries']:2d}  "
                f"nDCG={summary['nDCG@10']:.3f}  a-nDCG={summary['a-nDCG@10']:.3f}  "
                f"StRecall={summary['StRecall@10']:.3f}  Judged={summary['Judged@10']:.3f}  "
                f"Red={summary['Redundancy@10']:.3f}"
            )
        per_query_rows.append(per_query.assign(system=system, method=method))

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(out, index=False)
    pd.concat(per_query_rows, ignore_index=True).to_csv(
        resolve(args.per_query_out), index=False
    )
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
