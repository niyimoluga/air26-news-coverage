"""Latency table: base systems, rerankers, and a CPU cross-encoder check.

* Base systems: read the median-of-5 measurements saved by ``run_all`` on the
  GPU (L40S).
* Rerankers: timed here on the evaluation queries (CPU; the story cap is
  Jaccard on the candidate texts and never touches the GPU).
* Cross-encoder on CPU: benchmarked on a sample of queries so the report can
  state the GPU/CPU ratio without re-running the whole pipeline.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from ..data.common import load_config, resolve
from ..retrieval.crossencoder import DEFAULT_MODEL as CE_MODEL
from ..retrieval.crossencoder import CrossEncoderRetriever, load_model
from ..rerank.apply import load_doc_meta, prepare_candidates
from ..rerank.earliness import apply_earliness
from ..rerank.outlet_cap import apply_outlet_cap
from ..rerank.story_cap import apply_story_cap

RERANKERS = {
    "story_cap": lambda c: apply_story_cap(c),
    "outlet_cap_m2": lambda c: apply_outlet_cap(c, m=2),
    "earliness": lambda c: apply_earliness(c, lam=0.0),
    "combo": lambda c: apply_earliness(apply_outlet_cap(apply_story_cap(c), m=2), lam=0.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency-csv", default="results/runs/latency.csv")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--qrels", default="results/qrels/qrels_doc.csv")
    parser.add_argument("--queries", default="queries/queries.csv")
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--systems", default="bm25,dense,crossencoder,hybrid")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--cpu-ce-queries", type=int, default=10)
    parser.add_argument("--out", default="results/metrics/latency_summary.csv")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    docs_dir = resolve(args.docs_dir or cfg["paths"]["docs_dir"])
    qrels = pd.read_csv(resolve(args.qrels), dtype={"query_id": str})
    query_ids = set(qrels["query_id"].unique())
    queries = pd.read_csv(resolve(args.queries), dtype=str, keep_default_na=False)
    query_text = dict(zip(queries["qid"], queries["text"]))
    months = sorted({c[:7] for c in qrels["iteration"].unique()})
    doc_meta = load_doc_meta(docs_dir, months)

    rows = []

    # base systems, GPU, from run_all
    latency = pd.read_csv(resolve(args.latency_csv))
    latency = latency[latency["qid"].isin(query_ids)]
    for system, value in latency.groupby("system")["median_ms"].median().items():
        rows.append({"component": system, "device": "GPU (L40S)",
                     "median_ms": float(value), "repeats": 5, "source": "run_all"})

    # rerankers, CPU
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    candidates = {}
    for system in systems:
        run = pd.read_parquet(resolve(args.runs_dir) / f"{system}__none.parquet")
        run = run.rename(columns={"qid": "query_id"})
        run = run[run["query_id"].isin(query_ids)]
        candidates[system] = {
            qid: prepare_candidates(group, doc_meta, args.top_k)
            for qid, group in run.groupby("query_id", sort=True)
        }

    for name, function in RERANKERS.items():
        timings = []
        for system in systems:
            for frame in candidates[system].values():
                started = time.perf_counter()
                function(frame)
                timings.append((time.perf_counter() - started) * 1000.0)
        rows.append({"component": name, "device": "CPU",
                     "median_ms": float(np.median(timings)),
                     "repeats": len(timings), "source": "timed here"})

    # cross-encoder on CPU (sample)
    if args.cpu_ce_queries > 0 and "bm25" in candidates:
        model = load_model(CE_MODEL, device="cpu")
        retriever = CrossEncoderRetriever(model)
        sample = list(candidates["bm25"].items())[: args.cpu_ce_queries]
        timings = []
        for qid, frame in sample:
            text = frame["text"].tolist()
            doc_ids = frame["doc_id"].tolist()
            started = time.perf_counter()
            retriever.rerank(query_text.get(qid, ""), doc_ids, text, k=args.top_k)
            timings.append((time.perf_counter() - started) * 1000.0)
        rows.append({"component": "crossencoder", "device": "CPU",
                     "median_ms": float(np.median(timings)),
                     "repeats": len(timings), "source": f"sample of {len(timings)} queries"})

    out = pd.DataFrame(rows)
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(out.round(2).to_string(index=False))
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
