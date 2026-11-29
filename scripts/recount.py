import pandas as pd
m = pd.read_csv("queries/candidates_final.csv", dtype=str, keep_default_na=False)
q = pd.read_csv("queries/queries.csv", dtype=str, keep_default_na=False)
ev = set(q[q.status == "eval"].qid)
m = m[m.qid.isin(ev)].copy()
m["grade"] = pd.to_numeric(m["grade"], errors="coerce")
m["story"] = [s.strip() if s.strip() else c for c, s in zip(m.cluster_id, m.same_as)]
rel = m[m.grade == 2].groupby("qid")["story"].nunique().reindex(sorted(ev), fill_value=0)
print("evaluation queries:", len(ev))
print("with >=3 relevant stories:", int((rel >= 3).sum()), "/", len(ev), "(plan: >=45)")
print("below 3:", rel[rel < 3].to_dict())
print("exactly 3 (no spare):", rel[rel == 3].index.tolist())
