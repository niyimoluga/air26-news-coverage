"""Manual cluster-precision check (design document, section 4, Validation).

Two sampling frames:

* ``--frame all``   random clusters with at least 3 documents (the clustering
                    as a whole, including template pages).
* ``--frame qrels`` random clusters that are *relevant in the final qrels*
                    (story_grade >= 2) with at least 3 documents. These are the
                    clusters behind every reported number, so their precision is
                    the one that matters for the claims.

Step 1 (make a sheet):   python scripts/cluster_precision.py --frame all
                         python scripts/cluster_precision.py --frame qrels
   Samples 30 random clusters (seed 42), picks 3 random members of each and
   writes queries/cluster_precision_sheet.csv (all) or
   queries/cluster_precision_sheet_qrels.csv (qrels). The sheets contain
   article text, so they are gitignored and must be shared privately.

Step 2 (a person fills it): column same_story = y if the three articles are the
   SAME underlying article (copies, light edits, truncated copies); n if at least
   one is something else (a separately written report about the same event, or a
   template page about a different place or item). The rule is "same underlying
   article text", not "same event".

Step 3 (score):          python scripts/cluster_precision.py --frame all --score
                         python scripts/cluster_precision.py --frame qrels --score
   Writes results/metrics/cluster_precision.csv (all) or
   results/metrics/cluster_precision_qrels.csv (qrels) with the precision and a
   Wilson 95 % CI.

The two output files are separate on purpose, so one run does not overwrite the
other. Use --sheet / --out to override the paths.
"""

import argparse
import glob
import math
import os
import re

import pandas as pd

FRAMES = {
    "all": ("queries/cluster_precision_sheet.csv", "results/metrics/cluster_precision.csv"),
    "qrels": ("queries/cluster_precision_sheet_qrels.csv",
              "results/metrics/cluster_precision_qrels.csv"),
}


def clean(t, n):
    return re.sub(r"\s+", " ", str(t or "")).strip()[:n]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def relevant_clusters():
    """Cluster ids that are relevant (story_grade >= 2) in the final qrels."""
    sm = pd.read_csv("results/qrels/story_map.csv", dtype={"qid": str, "cluster_id": str})
    return set(sm.loc[sm["story_grade"].astype(int) >= 2, "cluster_id"].unique())


def make(n_groups, per, seed, frame, sheet):
    cl = pd.concat(
        [pd.read_parquet(f, columns=["cluster_id", "size", "hosts"])
         for f in sorted(glob.glob("data/processed/clusters_*.parquet"))]
    )
    cand = cl[cl["size"] >= 3].copy()
    if frame == "qrels":
        keep = relevant_clusters()
        cand = cand[cand["cluster_id"].isin(keep)]
    if cand.empty:
        raise SystemExit(f"no clusters in frame {frame}")

    pick = cand.sample(n=min(n_groups, len(cand)), random_state=seed).sort_values("cluster_id")
    docs = pd.concat(
        [pd.read_parquet(f, columns=["doc_id", "cluster_id", "title", "text"])
         for f in sorted(glob.glob("data/processed/docs_*.parquet"))]
    )
    docs = docs[docs["cluster_id"].isin(set(pick["cluster_id"]))]

    rows = []
    for i, r in enumerate(pick.itertuples(), 1):
        m = docs[docs["cluster_id"] == r.cluster_id].sample(n=min(per, len(docs[docs["cluster_id"] == r.cluster_id])), random_state=seed)
        row = {"group": i, "cluster_id": r.cluster_id, "size": int(r.size), "hosts": int(r.hosts)}
        for j, d in enumerate(m.itertuples(), 1):
            row[f"title_{j}"] = clean(d.title, 150)
            row[f"text_{j}"] = clean(d.text, 400)
        row["same_story"] = ""
        row["notes"] = ""
        rows.append(row)

    os.makedirs(os.path.dirname(sheet), exist_ok=True)
    pd.DataFrame(rows).to_csv(sheet, index=False)
    print(f"frame={frame}: {len(rows)} groups -> {sheet} (fill same_story with y or n)")


def score(sheet, out):
    s = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    v = s["same_story"].str.strip().str.lower()
    assert v.isin(["y", "n"]).all(), f"{int((~v.isin(['y', 'n'])).sum())} rows are not y/n"
    k, n = int((v == "y").sum()), len(v)
    lo, hi = wilson(k, n)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(
        [{"groups": n, "same_story": k, "precision": k / n, "ci_low": lo,
          "ci_high": hi, "members_per_group": 3, "sample_seed": 42}]
    ).to_csv(out, index=False)
    print(f"cluster precision: {k}/{n} = {k/n:.1%} (Wilson 95 % CI {lo:.1%} to {hi:.1%}) -> {out}")
    bad = s[v == "n"]
    if len(bad):
        print("groups marked n:", bad["cluster_id"].tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", choices=sorted(FRAMES), default="all")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--groups", type=int, default=30)
    ap.add_argument("--per", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sheet", default=None, help="override the sheet path")
    ap.add_argument("--out", default=None, help="override the score output path")
    a = ap.parse_args()

    default_sheet, default_out = FRAMES[a.frame]
    sheet = a.sheet or default_sheet
    out = a.out or default_out
    if a.score:
        score(sheet, out)
    else:
        make(a.groups, a.per, a.seed, a.frame, sheet)
