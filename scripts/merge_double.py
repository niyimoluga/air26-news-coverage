import pandas as pd, glob
parts = [pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob("queries/split2/done_*.csv"))]
d = pd.concat(parts, ignore_index=True)
print("rows:", len(d), " blank grades:", int((d.grade.str.strip() == "").sum()), " annotators:", d.annotator.value_counts().to_dict())
d.to_csv("queries/final_double_candidates.csv", index=False)
