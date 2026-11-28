import pandas as pd, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)

q = pd.read_csv("queries/queries.csv", dtype=str, keep_default_na=False)
deep = pd.read_csv("queries/seed_shortlist_deep.csv", dtype=str, keep_default_na=False)
deep["n"] = deep.n_headline_groups.astype(int); deep["docs"] = deep.event_docs.astype(int)

junk = re.compile(r"\bbuy\b|tickets|predictions|picks|odds|player props|best bets|today in history|"
                  r"how to watch|live updates?|horoscope|coupon|\bphilips\b", re.I)
titles = {}
for m in sorted(set(q.month)):
    c = pd.read_parquet(f"data/processed/clusters_{m}.parquet", columns=["cluster_id", "rep_title"])
    titles.update(dict(zip(c.cluster_id, c.rep_title)))

used = set(q.seed_cluster)
rows = []
for m, g in deep.groupby("month"):
    used_t = [titles[c] for c in used if c.startswith(m) and c in titles]
    for r in g.itertuples():
        if r.cluster_id in used or r.n < 3 or junk.search(r.rep_title): continue
        if used_t:
            X = TfidfVectorizer(stop_words="english").fit_transform([r.rep_title] + used_t)
            if cosine_similarity(X[0], X[1:]).max() > 0.25: continue      # same event as a query we already have
        rows.append(r)
c = pd.DataFrame(rows)
if c.empty: raise SystemExit("no new candidates; raise --per-month or lower the threshold")
# one row per event: drop near-duplicate titles inside the same month, keep the richest
keep = []
for m, g in c.sort_values(["n", "docs"], ascending=False).groupby("month"):
    seen = []
    for r in g.itertuples():
        if seen:
            X = TfidfVectorizer(stop_words="english").fit_transform([r.rep_title] + seen)
            if cosine_similarity(X[0], X[1:]).max() > 0.25: continue
        seen.append(r.rep_title); keep.append(r)
out = pd.DataFrame(keep).sort_values(["n", "docs"], ascending=False)
print(len(out), "candidate events (not used, >=3 headline groups, one row per event)")
print(out[["month", "cluster_id", "n", "docs", "rep_title"]].head(40).to_string(index=False))
out.to_csv("queries/new_seed_candidates.csv", index=False)
