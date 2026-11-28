import pandas as pd, os, shutil
main = pd.read_csv("/home/larry/air26-news-coverage/queries/candidates_final.csv", dtype=str, keep_default_na=False)
dbl = pd.read_csv("/home/larry/air26-news-coverage/queries/final_double_candidates.csv", dtype=str, keep_default_na=False)
os.makedirs("/home/larry/air26-news-coverage/backups", exist_ok=True)
shutil.copy("/home/larry/air26-news-coverage/queries/final_double_candidates.csv", "/home/larry/air26-news-coverage/backups/final_double_candidates_NOT_INDEPENDENT.csv")
for c in ["grade", "same_as", "annotator", "notes"]:
    dbl[c] = ""
people = sorted(p for p in main.annotator.str.strip().str.lower().unique() if p)
main_by_q = main.assign(a=main.annotator.str.strip().str.lower()).groupby("qid")["a"].agg(lambda s: s.mode().iloc[0])
nxt = {p: people[(i + 1) % len(people)] for i, p in enumerate(people)}   # rotation: person -> next person
dbl["assigned_to"] = dbl.qid.map(main_by_q).map(nxt)
print("annotators found in main sheet:", people, " rotation:", nxt)
os.makedirs("/home/larry/air26-news-coverage/queries/split2", exist_ok=True)
for p, g in dbl.groupby("assigned_to"):
    g.drop(columns="assigned_to").to_csv(f"/home/larry/air26-news-coverage/queries/split2/double_for_{p}.csv", index=False)
    print(f"  {p}: {len(g)} rows")
