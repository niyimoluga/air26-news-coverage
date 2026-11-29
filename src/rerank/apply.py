"""Apply the rerankers to the base runs.

Pipeline per system and query:

    base run (top-50) -> join doc metadata -> candidate frame
      text = title + first 800 chars, host, date = publish_date (fallback crawl)

    methods (main table, results/runs/):
      story_cap                  online near-duplicate cap, threshold 0.8
      outlet_cap_m1/m2/m3        at most m per host (m = 2 is the default)
      earliness                  z(score) + lam * earliness, lam from tune.py
      combo                      story_cap -> outlet_cap_m2 -> earliness(lam)

    ablations (never mixed into the main table):
      oracle_story_cap           story cap using cluster_id  -> results/runs_oracle/
      dedup_earliest             one doc per cluster, earliest -> results/runs_dedup/

The main methods never read cluster_id, qrels or hashes; the oracle ablation
does, and is written to a separate directory for that reason.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..data.common import load_config, load_manifest, resolve, select_months
from .earliness import LAMBDA_GRID, apply_earliness
from .outlet_cap import DEFAULT_M, apply_outlet_cap
from .story_cap import DEFAULTS as STORY_DEFAULTS
from .story_cap import apply_story_cap

# "none" is not written here: the base run (``{system}__none.parquet``) is the
# reference and must never be overwritten by a reranker pass.
MAIN_METHODS = ("story_cap", "outlet_cap_m1", "outlet_cap_m2",
                "outlet_cap_m3", "earliness", "combo")


def _plausible_date(publish: pd.Series, warc: pd.Series) -> pd.Series:
    """publish_date when it is 0..30 days before the crawl, else warc_date."""
    publish = pd.to_datetime(publish, utc=True, errors="coerce")
    warc = pd.to_datetime(warc, utc=True, errors="coerce")
    delta_days = (warc - publish).dt.total_seconds() / 86400.0
    plausible = publish.notna() & delta_days.between(0, 30)
    return publish.where(plausible, warc)


def load_doc_meta(docs_dir: Path, months: list[str]) -> pd.DataFrame:
    frames = []
    for month in months:
        frames.append(
            pd.read_parquet(
                docs_dir / f"docs_{month}.parquet",
                columns=["doc_id", "cluster_id", "host", "title", "text",
                         "publish_date", "warc_date"],
            )
        )
    docs = pd.concat(frames, ignore_index=True)
    docs["date"] = _plausible_date(docs["publish_date"], docs["warc_date"])
    docs["text"] = (
        docs["title"].fillna("").astype(str)
        + " "
        + docs["text"].fillna("").astype(str).str.slice(0, 800)
    )
    return docs[["doc_id", "cluster_id", "host", "text", "date"]]


def prepare_candidates(run: pd.DataFrame, docs: pd.DataFrame, top_k: int) -> pd.DataFrame:
    candidates = run[run["rank"] <= top_k].merge(docs, on="doc_id", how="left")
    missing = int(candidates["text"].isna().sum())
    if missing:
        raise ValueError(f"{missing} candidate docs missing metadata")
    return candidates.reset_index(drop=True)


def apply_method(
    candidates: pd.DataFrame,
    method: str,
    *,
    lam: float,
) -> pd.DataFrame:
    if method == "story_cap":
        return apply_story_cap(candidates)
    if method.startswith("outlet_cap_m"):
        m = int(method.rsplit("m", 1)[1])
        return apply_outlet_cap(candidates, m=m)
    if method == "earliness":
        return apply_earliness(candidates, lam=lam)
    if method == "combo":
        frame = apply_story_cap(candidates)
        frame = apply_outlet_cap(frame, m=DEFAULT_M)
        return apply_earliness(frame, lam=lam)
    raise ValueError(f"unknown method {method}")


def _rank(frame: pd.DataFrame, id_col: str = "qid") -> pd.DataFrame:
    """Per-query ranks 1..n, not a global counter over the concatenated frame."""
    frame = frame.reset_index(drop=True)
    frame["rank"] = frame.groupby(id_col).cumcount() + 1
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", default="bm25,dense,crossencoder,hybrid")
    parser.add_argument("--methods", default=",".join(MAIN_METHODS))
    parser.add_argument("--lam", type=float, default=0.25,
                        help="earliness weight; must be frozen by tune.py first")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--out-dir", default="results/runs")
    parser.add_argument("--oracle-dir", default="results/runs_oracle")
    parser.add_argument("--dedup-dir", default="results/runs_dedup")
    parser.add_argument("--only", default="main,oracle,dedup",
                        help="comma-separated subset of main,oracle,dedup")
    parser.add_argument("--months", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    docs_dir = resolve(args.docs_dir or cfg["paths"]["docs_dir"])
    runs_dir = resolve(args.runs_dir)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = set(methods) - set(MAIN_METHODS)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}")
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if args.lam not in LAMBDA_GRID:
        print(f"[warn] lam={args.lam} is not in the pre-registered grid {LAMBDA_GRID}")

    months = select_months(load_manifest(cfg["paths"]["manifest"]), args.months)["month"].tolist()
    docs = load_doc_meta(docs_dir, months)
    print(f"[data] {len(docs):,} documents from {len(months)} months")

    for system in systems:
        run_path = runs_dir / f"{system}__none.parquet"
        if not run_path.exists():
            raise FileNotFoundError(f"missing {run_path}; run P6 retrieval first")
        run = pd.read_parquet(run_path)
        print(f"\n[{system}] {run.qid.nunique()} queries, {len(run):,} rows")

        for method in methods:
            rows = []
            for qid, group in run.groupby("qid", sort=True):
                candidates = prepare_candidates(group, docs, args.top_k)
                out = apply_method(candidates, method, lam=args.lam)
                out["qid"] = qid
                rows.append(out)
            frame = _rank(pd.concat(rows, ignore_index=True))
            keep = ["qid", "system", "month", "doc_id", "rank", "score"]
            frame["system"] = system
            if "month" not in frame.columns:
                frame["month"] = frame["qid"].map(
                    run.drop_duplicates("qid").set_index("qid")["month"]
                )
            out_dir = resolve(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            frame[keep].to_parquet(out_dir / f"{system}__{method}.parquet",
                                   index=False, compression="zstd")
            print(f"  [main]   {method:14s} {len(frame):,} rows")

        if "oracle" in only:
            rows = []
            for qid, group in run.groupby("qid", sort=True):
                candidates = prepare_candidates(group, docs, args.top_k)
                candidates = candidates.sort_values("score", ascending=False, kind="stable")
                oracle = candidates.groupby("cluster_id", sort=False).head(1)
                oracle["qid"] = qid
                rows.append(oracle)
            frame = _rank(pd.concat(rows, ignore_index=True))
            frame["system"] = system
            frame["month"] = frame["qid"].map(
                run.drop_duplicates("qid").set_index("qid")["month"]
            )
            oracle_dir = resolve(args.oracle_dir)
            oracle_dir.mkdir(parents=True, exist_ok=True)
            frame[["qid", "system", "month", "doc_id", "rank", "score"]].to_parquet(
                oracle_dir / f"{system}__oracle_story_cap.parquet",
                index=False, compression="zstd",
            )
            print(f"  [oracle] oracle_story_cap {len(frame):,} rows")

        if "dedup" in only:
            rows = []
            for qid, group in run.groupby("qid", sort=True):
                candidates = prepare_candidates(group, docs, args.top_k)
                candidates = candidates.sort_values(
                    ["cluster_id", "date"], ascending=[True, True], kind="stable"
                )
                dedup = candidates.groupby("cluster_id", sort=False).head(1)
                dedup = dedup.sort_values("score", ascending=False, kind="stable")
                dedup["qid"] = qid
                rows.append(dedup)
            frame = _rank(pd.concat(rows, ignore_index=True))
            frame["system"] = system
            frame["month"] = frame["qid"].map(
                run.drop_duplicates("qid").set_index("qid")["month"]
            )
            dedup_dir = resolve(args.dedup_dir)
            dedup_dir.mkdir(parents=True, exist_ok=True)
            frame[["qid", "system", "month", "doc_id", "rank", "score"]].to_parquet(
                dedup_dir / f"{system}__dedup_earliest.parquet",
                index=False, compression="zstd",
            )
            print(f"  [dedup]  dedup_earliest {len(frame):,} rows")


if __name__ == "__main__":
    main()
