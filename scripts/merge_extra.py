import pandas as pd, shutil
F, X = "queries/candidates_final.csv", "queries/candidates_extra.csv"
shutil.copy(F, "backups/candidates_final_before_extra.csv")
f = pd.read_csv(F, dtype=str, keep_default_na=False)
x = pd.read_csv(X, dtype=str, keep_default_na=False)
assert list(f.columns) == list(x.columns), f"column mismatch:\n{list(f.columns)}\n{list(x.columns)}"
g = pd.to_numeric(x["grade"], errors="coerce")
assert g.isin([0, 1, 2]).all(), f"{int((~g.isin([0, 1, 2])).sum())} extra rows have a blank or invalid grade"
assert (x["annotator"].str.strip() != "").all(), "annotator missing on some extra rows"
dup = set(zip(f.qid, f.cluster_id)) & set(zip(x.qid, x.cluster_id))
assert not dup, f"{len(dup)} rows already in candidates_final.csv, e.g. {list(dup)[:3]}"
out = pd.concat([f, x], ignore_index=True)
out.to_csv(F, index=False)
print(f"candidates_final.csv: {len(f)} + {len(x)} = {len(out)} rows, {out.qid.nunique()} queries")
