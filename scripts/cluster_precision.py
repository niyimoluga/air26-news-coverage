"""Manual cluster-precision check (design document, section 4, Validation).

Step 1 (make the sheet):   python scripts/cluster_precision.py
   Samples 30 random clusters with >= 3 articles (seed 42), picks 3 random members of each and writes
   queries/cluster_precision_sheet.csv (gitignored: it contains article text).
Step 2 (a person fills it): column same_story = y if the three articles report the SAME story (wire copies,
   light edits and truncations count as the same), n if at least one is about something else.
Step 3 (score):             python scripts/cluster_precision.py --score
   Writes results/metrics/cluster_precision.csv (no article text) with the precision and a Wilson 95 % CI.
"""
import argparse, glob, math, os, re
import pandas as pd

SHEET = "queries/cluster_precision_sheet.csv"
OUT = "results/metrics/cluster_precision.csv"

def clean(t, n):
    return re.sub(r"\s+", " ", str(t or "")).strip()[:n]

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def make(n_groups, per, seed):
    cl = pd.concat([pd.read_parquet(f, columns=["cluster_id", "size", "hosts"])
                    for f in sorted(glob.glob("data/processed/clusters_*.parquet"))])
    cand = cl[cl["size"] >= 3]
    pick = cand.sample(n=min(n_groups, len(cand)), random_state=seed).sort_values("cluster_id")
    docs = pd.concat([pd.read_parquet(f, columns=["doc_id", "cluster_id", "title", "text"])
                      for f in sorted(glob.glob("data/processed/docs_*.parquet"))])
    docs = docs[docs.cluster_id.isin(set(pick.cluster_id))]
    rows = []
    for i, r in enumerate(pick.itertuples(), 1):
        m = docs[docs.cluster_id == r.cluster_id].sample(n=per, random_state=seed)
        row = {"group": i, "cluster_id": r.cluster_id, "size": r.size, "hosts": r.hosts}
        for j, d in enumerate(m.itertuples(), 1):
            row[f"title_{j}"] = clean(d.title, 150)
            row[f"text_{j}"] = clean(d.text, 400)
        row["same_story"] = ""; row["notes"] = ""
        rows.append(row)
    os.makedirs("queries", exist_ok=True)
    pd.DataFrame(rows).to_csv(SHEET, index=False)
    print(f"{len(rows)} groups -> {SHEET}  (gitignored; fill the same_story column with y or n)")

def score():
    s = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    v = s.same_story.str.strip().str.lower()
    assert v.isin(["y", "n"]).all(), f"{int((~v.isin(['y','n'])).sum())} rows are not y/n"
    k, n = int((v == "y").sum()), len(v)
    lo, hi = wilson(k, n)
    os.makedirs("results/metrics", exist_ok=True)
    pd.DataFrame([{"groups": n, "same_story": k, "precision": k / n, "ci_low": lo, "ci_high": hi,
                   "members_per_group": 3, "sample_seed": 42}]).to_csv(OUT, index=False)
    print(f"cluster precision: {k}/{n} = {k/n:.1%}  (Wilson 95 % CI {lo:.1%} to {hi:.1%}) -> {OUT}")
    bad = s[v == "n"]
    if len(bad): print("groups marked n:", bad.cluster_id.tolist())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", action="store_true"); ap.add_argument("--groups", type=int, default=30)
    ap.add_argument("--per", type=int, default=3); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    score() if a.score else make(a.groups, a.per, a.seed)
