"""Build the evaluation qrels (answer key) from the final judgments.

Input
-----
judgments file                qid, cluster_id, grade, same_as, annotator, notes
                              eval -> queries/final_judgments.csv (default)
                              pilot -> queries/judgments.csv (--status pilot)
queries/queries.csv           only rows with the selected status are used
data/processed/docs_*.parquet doc_id, cluster_id (the retrieval pools)

Output (results/qrels/, no article text, safe to commit)
---------------------------------------------------------
story_map.csv        qid, cluster_id, story_id, grade, story_grade
qrels_doc.csv        query_id, iteration (= story_id), doc_id, relevance  (story_grade >= 2)
qrels_doc_grade1.csv sensitivity variant: story_grade >= 1 also counts as relevant
qrels_doc_judged.csv all judged stories with relevance = story_grade (for Judged@10)

Column names are the canonical ones ir_measures requires (`query_id`, `doc_id`,
`relevance`, optional `iteration`); short aliases such as `qid`/`rel` are
rejected by its QrelsConverter. Run files must be renamed the same way before
evaluation (see `src/eval/metrics.py`).

Rules
-----
* Relevance is story-level: `same_as` links inside one query are merged with
  union-find; the story id is the smallest cluster_id in the group.
* A merged group takes the **maximum** grade of its members (a story is
  relevant if any of its copies was judged relevant). Conflicts are reported;
  on the current data there are none.
* Every document of a relevant story is relevant; unjudged clusters are absent
  from the qrels, i.e. treated as non-relevant by the metrics.
* The qrels are keyed on `iteration = story_id`, which is what ir_measures
  needs for alpha-nDCG and subtopic recall.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..data.common import resolve


def _find(parent: dict[str, str], x: str) -> str:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def build_story_map(judgments: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Resolve same_as merges into one story_id per group.

    Returns the augmented frame plus the number of clusters whose own grade
    differs from the resolved story grade (0 on the current data).
    """
    rows: list[dict] = []
    conflicts = 0
    for qid, group in judgments.groupby("qid", sort=True):
        ids = list(group["cluster_id"])
        parent = {c: c for c in ids}
        for row in group.itertuples(index=False):
            target = str(row.same_as).strip()
            if not target:
                continue
            if target not in parent:
                raise ValueError(
                    f"{qid}: same_as {target} (from {row.cluster_id}) is not a "
                    "candidate of this query"
                )
            a, b = _find(parent, row.cluster_id), _find(parent, target)
            if a != b:
                parent[max(a, b)] = min(a, b)  # smallest id stays the root

        grade = dict(zip(group["cluster_id"], group["grade"]))
        story_grade: dict[str, int] = {}
        for c in ids:
            root = _find(parent, c)
            story_grade[root] = max(story_grade.get(root, 0), int(grade[c]))

        for c in ids:
            root = _find(parent, c)
            if int(grade[c]) != story_grade[root]:
                conflicts += 1
            rows.append(
                {
                    "qid": qid,
                    "cluster_id": c,
                    "story_id": root,
                    "grade": int(grade[c]),
                    "story_grade": story_grade[root],
                }
            )
    return pd.DataFrame(rows), conflicts


def load_docs(docs_dir: Path, months: list[str]) -> pd.DataFrame:
    frames = []
    for month in months:
        path = docs_dir / f"docs_{month}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run P1 first")
        frames.append(pd.read_parquet(path, columns=["doc_id", "cluster_id"]))
    docs = pd.concat(frames, ignore_index=True)
    if docs["cluster_id"].isna().any():
        raise ValueError("some documents have no cluster_id; re-run P2")
    return docs


def expand(
    story_map: pd.DataFrame,
    docs: pd.DataFrame,
    min_grade: int,
    out_path: Path,
    rel_col: str | None = None,
) -> pd.DataFrame:
    """All documents of every story with story_grade >= min_grade.

    ``rel_col`` sets the relevance value (default: binary 1). Use
    ``rel_col="story_grade"`` for the judged file that Judged@10 reads.
    """
    columns = ["qid", "story_id", "cluster_id"]
    if rel_col is not None and rel_col not in columns:
        columns.append(rel_col)
    relevant = story_map[story_map["story_grade"] >= min_grade][columns]
    merged = relevant.merge(docs, on="cluster_id", how="left")
    missing = int(merged["doc_id"].isna().sum())
    if missing:
        raise ValueError(f"{missing} relevant cluster(s) have no documents in the pool")

    keep = ["qid", "story_id", "doc_id"]
    if rel_col is not None:
        keep.append(rel_col)
    out = (
        merged[keep]
        .rename(columns={"story_id": "iteration"})
        .drop_duplicates(["qid", "iteration", "doc_id"])
        .sort_values(["qid", "iteration", "doc_id"])
        .reset_index(drop=True)
    )
    out["rel"] = out[rel_col] if rel_col is not None else 1
    out = out.rename(
        columns={"qid": "query_id", "iteration": "iteration",
                 "doc_id": "doc_id", "rel": "relevance"}
    )
    out = out[["query_id", "iteration", "doc_id", "relevance"]]
    out.to_csv(out_path, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", default="eval", choices=["eval", "pilot"],
                        help="which query set to build qrels for")
    parser.add_argument("--judgments", default=None,
                        help="default: final_judgments.csv for eval, judgments.csv for pilot")
    parser.add_argument("--queries", default="queries/queries.csv")
    parser.add_argument("--docs-dir", default="data/processed")
    parser.add_argument("--out-dir", default=None,
                        help="default: results/qrels for eval, results/qrels_pilot for pilot")
    args = parser.parse_args()

    if args.judgments is None:
        args.judgments = ("queries/final_judgments.csv" if args.status == "eval"
                          else "queries/judgments.csv")
    if args.out_dir is None:
        args.out_dir = "results/qrels" if args.status == "eval" else "results/qrels_pilot"

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judgments = pd.read_csv(
        resolve(args.judgments), dtype=str, keep_default_na=False
    )
    queries = pd.read_csv(resolve(args.queries), dtype=str, keep_default_na=False)
    eval_qids = queries.loc[queries["status"] == args.status, "qid"].tolist()
    if not eval_qids:
        raise SystemExit(f"no queries with status={args.status}")

    judgments = judgments[judgments["qid"].isin(set(eval_qids))].copy()
    judgments["grade"] = pd.to_numeric(judgments["grade"], errors="coerce")
    if not judgments["grade"].isin([0, 1, 2]).all():
        raise ValueError("blank or invalid grades in the judgments")
    if judgments.duplicated(["qid", "cluster_id"]).any():
        raise ValueError("duplicate (qid, cluster_id) rows in the judgments")
    judgments["grade"] = judgments["grade"].astype(int)

    story_map, conflicts = build_story_map(judgments)
    story_map.to_csv(out_dir / "story_map.csv", index=False)
    print(
        f"story map: {len(story_map)} clusters -> "
        f"{story_map.groupby('qid')['story_id'].nunique().sum()} stories "
        f"across {len(eval_qids)} queries"
    )
    print(f"merged clusters whose grade differs from the story grade: {conflicts}")

    months = sorted({c[:7] for c in story_map["cluster_id"]})
    docs = load_docs(resolve(args.docs_dir), months)
    print(f"documents loaded from {len(months)} monthly pools: {len(docs):,}")

    main_qrels = expand(story_map, docs, 2, out_dir / "qrels_doc.csv")
    expand(story_map, docs, 1, out_dir / "qrels_doc_grade1.csv")
    expand(story_map, docs, 0, out_dir / "qrels_doc_judged.csv",
           rel_col="story_grade")

    per_query = (
        main_qrels.groupby("query_id")
        .agg(stories=("iteration", "nunique"), docs=("doc_id", "nunique"))
        .reindex(sorted(eval_qids), fill_value=0)
    )
    print(
        f"relevant documents: {len(main_qrels):,} | "
        f"per query min {per_query['docs'].min()} "
        f"median {int(per_query['docs'].median())} "
        f"max {per_query['docs'].max()}"
    )
    print(
        f"queries with >=3 relevant stories: "
        f"{(per_query['stories'] >= 3).sum()} / {len(per_query)}"
    )
    low = per_query[per_query["stories"] < 3]["stories"].to_dict()
    if low:
        print("queries with fewer than 3:", low)
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
