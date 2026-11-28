import pandas as pd, re, shutil, datetime
from urllib.parse import urlparse

Q, DEEP = "queries/queries.csv", "queries/seed_shortlist_deep.csv"
q = pd.read_csv(Q, dtype=str, keep_default_na=False)
deep = pd.read_csv(DEEP, dtype=str, keep_default_na=False).drop_duplicates("cluster_id").set_index("cluster_id")
shutil.copy(Q, "backups/queries_before_replacement.csv")

DROP = ["E01", "E02", "E24", "E27", "E31", "E44", "E36", "E38"]       # < 3 relevant stories
PROMOTE = {"R07": "E51", "R03": "E52"}                                 # reserves that were already good new events
NEW = [  # qid, style, seed_cluster, text
    ("E53", "entity", "2024-02-C00400", "Kansas City Chiefs Super Bowl victory celebration"),
    ("E54", "descriptive", "2024-02-C00112", "reelection campaign reverses course and joins popular short-video app critics call a security risk"),
    ("E55", "descriptive", "2024-02-C03781", "gunfire in a major city's transit station leaves a commuter dead and several others hurt"),
    ("E56", "descriptive", "2024-01-C00050", "prosecutors decline to bring charges against a woman who suffered a miscarriage at home"),
    ("E57", "descriptive", "2024-01-C00129", "former president's cable news town hall draws a larger television audience than his rivals' debate"),
    ("E58", "descriptive", "2023-04-C00724", "quarterback prospects go early while others wait on the second night of the league's annual draft"),
]
need = DROP + list(PROMOTE)
missing = [x for x in need if x not in set(q.qid)]
assert not missing, f"not in queries.csv: {missing}"
assert not any(n[0] in set(q.qid) for n in NEW) and not any(v in set(q.qid) for v in PROMOTE.values()), "E51-E58 already exist"

def host_of(cid):
    if cid in deep.index and deep.loc[cid, "url"]:
        return urlparse(deep.loc[cid, "url"]).netloc.replace("www.", "")
    raise SystemExit(f"seed {cid} not found in {DEEP}; cannot fill seed_host")
def hint(month):
    return datetime.datetime.strptime(month, "%Y-%m").strftime("%b-%y")

q.loc[q.qid.isin(DROP), "status"] = "dropped"
rows = []
for old, new in PROMOTE.items():
    r = q[q.qid == old].iloc[0].to_dict()
    q.loc[q.qid == old, "status"] = "promoted"
    r.update(qid=new, status="eval", time_hint=hint(r["month"]), author="")
    rows.append(r)
for qid, style, cid, text in NEW:
    m = cid[:7]
    rows.append(dict(qid=qid, text=text, style=style, month=m, time_hint=hint(m), seed_cluster=cid,
                     seed_host=host_of(cid), author="", status="eval"))
    if cid in deep.index:   # overlap with the seed headline
        tok = lambda t: set(re.findall(r"[a-z0-9]+", t.lower()))
        a, b = tok(text), tok(deep.loc[cid, "rep_title"])
        ov = len(a & b) / max(1, len(a | b))
        if ov > 0.6: print(f"WARNING {qid}: text too close to the seed headline ({ov:.2f})")
out = pd.concat([q, pd.DataFrame(rows)[q.columns]], ignore_index=True)
out.to_csv(Q, index=False)
ev = out[out.status == "eval"]
print("status counts:", out.status.value_counts().to_dict())
print("eval styles:", ev["style"].value_counts().to_dict(), "(want 25/25)")
print("new rows with empty author (fill with the writer's name):", [r["qid"] for r in rows])
print(out[out.qid.isin([r["qid"] for r in rows])][["qid","style","month","time_hint","seed_cluster","seed_host","text"]].to_string(index=False, max_colwidth=60))
