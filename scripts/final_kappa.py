import pandas as pd, os
from sklearn.metrics import cohen_kappa_score


m = pd.read_csv("queries/candidates_final.csv", dtype=str, keep_default_na=False)
d = pd.read_csv("queries/final_double_candidates.csv", dtype=str, keep_default_na=False)

j = m.merge(d, on=["qid", "cluster_id"], suffixes=("_1", "_2"))
print(f"pairs: {len(j)} (double sheet has {len(d)})")
same = j[j.annotator_1.str.strip().str.lower() == j.annotator_2.str.strip().str.lower()]
print("pairs graded by the SAME person on both sides (must be 0):", len(same))

y1, y2 = j.grade_1.astype(int), j.grade_2.astype(int)
print(f"kappa={cohen_kappa_score(y1, y2, labels=[0,1,2]):.3f}  agreement={(y1 == y2).mean():.1%}")

os.makedirs("results/metrics", exist_ok=True)
dis = j[y1 != y2]
cols = [c for c in ["qid", "cluster_id", "title_1", "grade_1", "annotator_1", "grade_2", "annotator_2", "notes_1", "notes_2"] if c in dis.columns]
dis[cols].to_csv("results/metrics/final_disagreements.csv", index=False)
print(f"disagreements: {len(dis)} -> results/metrics/final_disagreements.csv")

mm = m.copy()
mm["grade"] = pd.to_numeric(mm["grade"], errors="coerce")
mm["story"] = [s.strip() if s.strip() else c for c, s in zip(mm.cluster_id, mm.same_as)]
rel = mm[mm.grade == 2].groupby("qid")["story"].nunique().reindex(sorted(mm.qid.unique()), fill_value=0)
print("\nqueries with >=3 relevant stories after same_as:", int((rel >= 3).sum()), "/", len(rel), "(plan: >=45/50)")
print("queries below 3:", rel[rel < 3].to_dict())
