import pandas as pd, re
m = pd.read_csv("/home/larry/air26-news-coverage/queries/candidates_final.csv", dtype=str, keep_default_na=False)
m["grade"] = pd.to_numeric(m["grade"], errors="coerce")

def key(t):
    t = re.sub(r"\s[-|–]\s[^-|–]{2,30}$", "", (t or "").lower())
    return re.sub(r"[^a-z0-9]", "", t)

m["raw"] = [s.strip() if s.strip() else c for c, s in zip(m.cluster_id, m.same_as)]
m["merged"] = [k if len(k) >= 35 else r for k, r in zip(m["title"].map(key), m["raw"])]
rel = m[m.grade == 2]
qids = sorted(m.qid.unique())
a = rel.groupby("qid")["raw"].nunique().reindex(qids, fill_value=0)
b = rel.groupby("qid")["merged"].nunique().reindex(qids, fill_value=0)
t = pd.DataFrame({"after_same_as": a, "after_headline_merge": b})
print("queries with >=3 relevant stories:")
print("  after same_as only      :", int((a >= 3).sum()), "/", len(qids))
print("  after headline merge    :", int((b >= 3).sum()), "/", len(qids), " (stricter; closer to the truth)")
print("\nqueries below 3 on the stricter count, and borderline (=3):")
print(t[b <= 3].to_string())
print("\nrelevant stories for the queries below 3:")
for q in t.index[b < 3]:
    g = rel[rel.qid == q].sort_values("size", ascending=False) if "size" in rel.columns else rel[rel.qid == q]
    print(f"\n{q}:")
    for r in g.head(6).itertuples():
        print("   ", r.cluster_id, "|", str(r.title)[:90])
import os; os.makedirs("results/metrics", exist_ok=True); t.to_csv("results/metrics/stories_per_query.csv")
