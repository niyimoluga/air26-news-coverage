# AIR26 — Many Outlets, One Story

Course project for **Advanced Information Retrieval (TU Graz, WS 2026/27)**.

News search returns many copies of the same wire story, so a ranked list can look
diverse while covering one story. This project builds a time-scoped test
collection from the Infini-News (CC-News) corpus, groups near-duplicate articles
into story clusters, judges relevance at the event level, and compares BM25,
bi-encoder, cross-encoder and hybrid retrieval on classic relevance **and**
coverage metrics. It then tests cheap rerankers (story cap, outlet cap,
earliness prior) that trade a little relevance for better coverage.

The submitted design document is in `docs/design_document.pdf`.

## Status

Completed. The pipeline runs end to end from a clean clone with
`bash scripts/run_all.sh`, and all 28 system × method rows reproduce with a
maximum absolute difference of 0.0.

| Stage | Result |
|---|---|
| Corpus | 170,781 English articles, 24 monthly pools |
| Story clusters | 124,409 (7,939 cross-host) |
| Queries | 50 evaluation + 10 pilot; 10 reserves (2 promoted, 1 retired) |
| Judgments | 829 main + 150 double; κ = 0.817 (quadratic 0.905) |
| Qrels | 581 stories, 2,090 relevant documents, 47/50 queries with ≥3 stories |
| Retrieval | 4 systems × 60 queries, 6,000 rows each; seed hit 93.3 % BM25/S3, 100 % dense/hybrid |
| Rerankers | story cap, outlet cap (m = 1/2/3), earliness, combo; oracle and dedup ablations |
| Evaluation | nDCG@10, α-nDCG@10, story recall, redundancy, effective sources, earliest, Judged@10, latency |
| Statistics | paired t-tests, bootstrap CIs, Holm correction, randomization tests |

## Key results

| Question | Finding |
|---|---|
| **RQ1: does nDCG hide redundancy?** | Yes. The four base systems reach nDCG@10 of 0.89–0.93, but story recall@10 is only 0.36–0.42. |
| **RQ2: does a cheap reranker help?** | The online story cap raises α-nDCG@10 by **+0.153** (95 % CI +0.120 … +0.187) and story recall by +0.285, and cuts redundancy by 0.404, at a cost of −0.156 nDCG (all Holm p < 0.001; pooled over four systems, n = 47 for coverage, 50 for nDCG). It needs no cluster labels and costs about 14 ms per query on CPU. |
| **What does not help** | The outlet cap changes nothing (Holm p = 1.0), the retrievers show no detectable difference (Holm p ≥ 0.43), and the earliness prior is a null result (λ = 0). |
| **RQ3: when is the trade favourable?** | From 6 relevant stories up, where the α-nDCG gain (+0.16 / +0.20) exceeds the nDCG loss (−0.07 / −0.10). At 3–5 stories the loss is larger than the gain, and the 2-story events (3 queries, exploratory) lose on both metrics. |
| **Evidence base** | 170,781 articles in 124,409 story clusters; 50 evaluation queries (47 with ≥3 relevant stories); 829 main + 150 independently double-judged cluster decisions, κ = 0.817. |

Everything reproduces with `bash scripts/run_all.sh`.

## Contents

[Status](#status) · [Key results](#key-results) · [Repository layout](#repository-layout) ·
[Data](#data) · [Setup](#setup) · [Reproduce everything](#reproduce-everything) ·
[Run the pipeline](#run-the-pipeline) · [Pilot evaluation](#pilot-evaluation) ·
[Full run](#full-run-60-queries-24-months) · [Final annotation](#final-annotation) ·
[Qrels](#qrels) · [Base systems](#base-systems) · [Rerankers](#rerankers) ·
[Figures](#figures) · [Deviations and limitations](#deviations-and-known-limitations) ·
[AI statement](#generative-ai-statement) · [Licence](#licence-and-citations)

## Repository layout

```
config/default.yaml            paths, filters, clustering parameters
data/manifest.csv              24-shard sample (one shard per month, 2023-01 to 2024-12)
data/processed/                gitignored: docs_*, clusters_*, embeddings, stats
queries/queries.csv            all queries (status: eval / pilot / reserve / dropped / retired)
queries/final_judgments*.csv   grades (no article text)
queries/query_allocation.csv   per-month query quota and author
queries/README.md              query and judgment protocol
src/data/                      common.py, preprocess.py, cluster.py
src/queries/                   select_seeds, build_candidates, make_sheets, validate_judgments, kappa
src/retrieval/                 bm25, dense, crossencoder, hybrid, run_all, embed_all
src/rerank/                    story_cap, outlet_cap, earliness, apply, tune
src/eval/                      build_qrels, metrics, stats, analysis, latency
scripts/00-09_*.sh             stage scripts (setup, preprocess, cluster, seeds, retrieval,
                               pool, kappa, seeds_full, retrieval_full, pool_final, kappa_final)
scripts/run_all.sh             every computational stage, in order (SKIP=... to skip stages)
scripts/*.py                   query and judging helpers: check_queries, add_replacements,
                               merge_extra, reset_split, merge_double, pick_new_seeds,
                               final_kappa, recount, count_stories
tests/                         test_common, test_retrieval, test_no_leakage (15 tests)
results/runs/                  gitignored: one parquet per system and method
results/metrics/               all metric tables (CSV)
results/qrels/, qrels_pilot/   story maps and doc-level qrels
results/figures/               the five figures
docs/design_document.pdf       the submitted design document
LICENSE                        MIT
```

Where each stage of the experimental setup lives:

| Activity | Location |
|---|---|
| Data loading | `src/data/common.py` (manifest, shard download), `data/manifest.csv` |
| Preprocessing | `src/data/preprocess.py` (filters), `src/data/cluster.py` (story clusters) |
| Training | **none** — all four systems use pretrained models and the rerankers are training-free; fine-tuning was a stretch goal and was not implemented |
| Evaluation | `src/eval/build_qrels.py`, `metrics.py`, `stats.py`, `latency.py` |
| Plot generation | `src/eval/analysis.py` → `results/figures/` |
| Query authoring and judgments | `src/queries/`, `queries/` |
| Rerankers | `src/rerank/` |

## Data

- Source: [ruggsea/infini-news-corpus](https://huggingface.co/datasets/ruggsea/infini-news-corpus)
  (CC-News derived), paper arXiv:2605.18337.
- Sample: 24 parquet shards, one per month, 2023-01–2024-12.
- Raw rows 565,515 → **170,781 English articles** after the filters
  (language `eng`, 300–20,000 chars, HTTP 200).
- **Article text is not redistributed.** The repo ships only the manifest and
  the download code (`src/data/common.py`, used by
  `scripts/01_preprocess.sh --download`). The derived metadata is used under the
  dataset terms.

## Setup

```bash
ssh artemis
conda activate air26          # torch 2.6+cu124, sentence-transformers, bm25s, datasketch, ir_measures
cd ~/air26-news-coverage
bash scripts/00_setup.sh
```

Dependencies are pinned in **`requirements.txt`**. Install PyTorch from the
CUDA index first (the command is at the top of that file), then
`pip install -r requirements.txt`.

If the cache with the 24 shards is not present, the preprocessing script
downloads missing shards from Hugging Face (`--download`). Override the cache
location with `CACHE_DIR=...`.

## Reproduce everything

```bash
bash scripts/run_all.sh
```

runs every computational stage in order — preprocessing, clustering, qrels,
S1–S4 retrieval, rerankers, metrics, statistics, analysis — and reproduces the
tables in this README exactly. Verified on a clean clone: all 28 system ×
method rows match the committed table with a maximum absolute difference of
**0.0**. Human steps (query authoring, annotation, the pool build) are not part
of the script. Run a subset with `SKIP=data,qrels,retrieval,...`, or see the
individual stages below.

### Human steps (not in the script)

The computational stages are automated; these were done by the team:

1. **Write the queries** — 50 evaluation + 10 pilot from the richness-ranked
   seed shortlist, two styles, checked with `scripts/check_queries.py`.
2. **Build the annotation pool** — `scripts/08_pool_final.sh` pools the top-10
   clusters of the four systems and writes the annotation sheets.
3. **Annotate** — about 15 candidate clusters per query, grade 2 / 1 / 0.
4. **Second pass** — a different person re-judges 3 clusters per query,
   independently.
5. **Replacement round** — eight queries with fewer than three relevant
   stories were replaced by E51–E58 and the new candidates were judged
   (`scripts/add_replacements.py`, `scripts/merge_extra.py`).
6. **Collect** — `python -m src.queries.make_sheets --mode collect --prefix final`
   turns the filled sheets into the slim judgment files.
7. **Kappa** — `scripts/09_kappa_final.sh` validates the judgments and computes
   κ.

## Run the pipeline

```bash
# P1 — 24 monthly docs files (expect 170,781 rows)
bash scripts/01_preprocess.sh

# P2 — per-month story clusters (parallel over months)
JOBS=8 bash scripts/02_cluster.sh

# P3 — seed clusters for writing the 10 pilot + 50 evaluation queries
bash scripts/03_seeds.sh

# P4 — BM25 + dense on the pilot queries (3 months)
bash scripts/04_retrieval.sh --months 2023-01,2023-06,2024-01 --strict

# P5 — pool + sheets (refuses to overwrite existing annotations; FORCE=1 to reset)
bash scripts/05_pool.sh
# people fill queries/candidates.csv and queries/double_candidates.csv
# after annotation:
python -m src.queries.make_sheets --mode collect
bash scripts/05_kappa.sh

# P6 — richness-ranked seed shortlist for the 50 evaluation queries
bash scripts/06_seeds_full.sh
# write the 50 evaluation queries into queries/queries.csv (status=eval)
# then S1-S4 on all 60 active queries over all 24 months
bash scripts/07_retrieval_full.sh --strict

# P7 — final pool from S1-S4 for the 50 evaluation queries
bash scripts/08_pool_final.sh

# optional: precompute all embeddings (24 months, ~160 s on the L40S)
python -m src.retrieval.embed_all

# smoke tests
python -m unittest discover -s tests -v
```

Expected outputs:

```
data/processed/docs_YYYY-MM.parquet       # doc_id, month, host, title, text, dates, text_hash, cluster_id
data/processed/clusters_YYYY-MM.parquet   # cluster_id, size, hosts, earliest dates, representative
data/processed/corpus_stats.csv
data/processed/cluster_stats.csv
data/processed/emb_*.npy                  # cached MiniLM embeddings
results/runs/bm25__none.parquet           # qid, system, month, doc_id, rank, score
results/runs/dense__none.parquet
results/runs/latency.csv
results/runs/seed_check.csv
queries/candidates.csv                    # gitignored: 138 candidates, titles/snippets
queries/double_candidates.csv             # gitignored: 30 rows for the second annotator
queries/judgments.csv                     # grades (no article text)
queries/judgments_double.csv              # second-annotator grades
queries/candidates_final.csv              # gitignored: 718 candidates (final pool)
queries/final_double_candidates.csv       # gitignored: 150 rows (3 per query)
queries/final_judgments.csv               # grades after collect (no article text)
queries/final_judgments_double.csv        # second-annotator grades after collect
results/metrics/pilot_kappa.csv
```

P4/P6 pilot result on the updated queries (v2): the seed cluster is in the
top-100 for **9/10 queries** with BM25 and the cross-encoder, and **10/10**
with dense and hybrid. The miss is P09 (Belichick): the query is descriptive
("veteran head coach parts ways with his NFL team after more than two decades")
and the seed article never says "veteran" or "parts ways"; BM25 ranks it 305,
dense 31, hybrid 75. That is a real entity-vs-descriptive effect (RQ3), not a
bug, and it is why the seed-hit threshold is 80 %.

Median latency per query (L40S, 3 months, 100 candidates):

| System | Median |
|---|---|
| BM25 (S1) | 0.4 ms |
| Dense (S2) | 12.0 ms |
| Cross-encoder (S3) | 116.5 ms |
| Hybrid RRF (S4) | 12.7 ms |

The cross-encoder is ~10x slower than dense retrieval because it scores 100
query-document pairs per query; the hybrid number includes both base runs plus fusion.

These pilot numbers are from the 3-month run; `results/runs/` now holds the
60-query run. Regenerate the pilot into a separate folder with
`bash scripts/04_retrieval.sh --months 2023-01,2023-06,2024-01 --out-dir results/runs_pilot`.

## Multi-month notes

Each query is retrieved **only from its own month's pool**. Clustering is done
per month; never merge clusters across months. The design document's
"3-shard pilot (22,613 articles)" is a separate feasibility sample of three
shards from one month; the 24-month run is the evaluation corpus.

## Pilot evaluation

Annotator 1 graded all 138 candidates; annotator 2 graded the 30-row double
sheet without seeing the first set.

| Metric | Value |
|---|---|
| Agreement | 96.7 % (29/30 pairs) |
| Cohen's κ | **0.935** (quadratic-weighted 0.977) |
| Confusion matrix | 7 (0,0), 3 (1,1), 1 (1,2), 19 (2,2) |
| Grade spread | 84 × 2, 17 × 1, 37 × 0 |
| Pilot pass | **9/10 events** with ≥3 relevant stories (plan: ≥8/10) |

The single disagreement is the expected 1-vs-2 borderline; nobody confused
different event (0) with same event (2). P01 (Hells Angels) is the only failure
with 1 relevant story. It is a tuning query and is kept out of the 50
evaluation queries.

**The counts are inflated by wire-story fragmentation.** P05 looks like 13
relevant clusters, but they are mostly rewrites of one report. Counting distinct
headlines after merging outlet suffixes gives:

| Query | Relevant clusters | Distinct headlines | Pass |
|---|---|---|---|
| P01 Hells Angels | 1 | 1 | no |
| P02 Poland tanks | 10 | 7 | yes |
| P03 Iraq central bank | 4 | 3 | yes |
| P04 Lunar New Year shooting | 11 | 11 | yes |
| P05 partygate report | 13 | 11 | yes |
| P06 Daniel Penny | 6 | 5 | yes |
| P07 Club Q plea | 4 | 3 | yes |
| P08 South Africa v. Israel | 8 | 8 | yes |
| P09 Belichick | 8 | 8 | yes |
| P10 spending deal | 9 | 8 | yes |

The pass is solid for P02, P04, P08, P09 and P10 (different developments) and
thin for P03, P05, P06 and P07 (one report rewritten). For the 50 evaluation
queries, seeds are therefore ranked by **distinct headlines per event**, not by
raw cluster size (`scripts/06_seeds_full.sh`).

P5 pool result: **138 candidates** (11–15 per query), **30 double-judged**
(3 per query). `05_pool.sh` refuses to overwrite the sheets once
`queries/candidates.csv` exists; use `FORCE=1` only to rebuild from scratch. The seed cluster was outside the top-10 clusters for P09, so it
was force-included (`seed_forced=True`). P04 shows the expected fragmentation:
the Monterey Park shooting appears as several single-article clusters plus one
8-copy seed cluster; the `same_as` field will merge the wire copies.

For a quick check on three months:

```bash
bash scripts/01_preprocess.sh --months 2023-01,2023-06,2024-01
JOBS=3 bash scripts/02_cluster.sh --months 2023-01,2023-06,2024-01
```

## Full run: 60 queries, 24 months

`scripts/07_retrieval_full.sh --strict` ran S1–S4 on the 10 pilot + 50
evaluation queries (60 active; the 10 reserves are not run), each query against
its own month's pool. Output: **6,000 rows per system** (60 × top-100).

| System | Seed in top-100 | Median latency | Median seed rank |
|---|---|---|---|
| BM25 (S1) | 93.3 % (56/60) | 0.95 ms | 4.5 |
| Dense (S2) | 100 % (60/60) | 15.8 ms | 6 |
| Cross-encoder (S3) | 93.3 % (56/60) | 125.8 ms | 5 |
| Hybrid RRF (S4) | 100 % (60/60) | 17.0 ms | 3.5 |

Four queries miss the seed for **BM25 and the cross-encoder**: E37, E10, E55
and P09. They are descriptive queries whose wording does not overlap the article
(P09: "veteran head coach parts ways…" vs "Bill Belichick is out in New
England"). The cross-encoder reranks the BM25 list, so its recall matches BM25.
That is the 80 % threshold doing its job, not a bug. Top-10 overlap between
systems is 35–67 %, so the four lists really differ.

The 0.4 ms BM25 figure in the pilot table above is the 3-month pilot; the full
24-month run is 0.95 ms (larger monthly pools).

## Final annotation

`scripts/08_pool_final.sh` pooled the top-10 clusters of all four systems for
the 50 evaluation queries, deduplicated and capped at 15: **718 candidates**,
plus **150 double rows** (3 per query).

Eight queries with fewer than 3 relevant stories (E01, E02, E24, E27, E31,
E36, E38, E44) were replaced by **E51–E58**: two promoted reserves and six new
events picked from `seed_shortlist_deep.csv` with `scripts/add_replacements.py`.
The 111 extra candidate rows were judged and merged with
`scripts/merge_extra.py`. Dropped queries keep their judgments and are marked
`status=dropped`.

| Item | Value |
|---|---|
| Main judgments | **829** (718 + 111 extra) |
| Independent double-judged | **150** |
| κ (double pass) | **0.817** (quadratic 0.905, agreement 90.7 %) |
| Disagreements | 14: six 1-vs-0, five 2-vs-1, one 0-vs-2, two adjacent |
| Queries with ≥3 relevant stories | **47/50** (plan ≥45); E17, E23, E30 have 2 |
| Queries with exactly 3 (no spare) | E09, E12, E18, E19, E45 |
| Main grader | `uju` (all 829 rows) |
| Double grader | `olaniyi` (all 150 rows, no overlap) |

Files: `queries/candidates_final.csv` (gitignored graded sheet),
`queries/final_judgments.csv` (tracked, 829 slim rows),
`queries/final_judgments_double.csv` (tracked, 150 rows). The two
`final_judgments*.csv` files are the `collect` output; do not hand-edit them.

### Reliability: the discarded first pass

The first double-judging pass returned **κ = 1.000 with 150/150 identical
grades**, which is not believable for a 3-level task. It was discarded and kept
in `backups/final_double_candidates_NOT_INDEPENDENT.csv`; the 150 rows were then
re-graded blind by a different person. The reported κ = 0.817 comes from that
second pass. This is documented because it shows independence must be enforced,
not assumed.

## Qrels

`python -m src.eval.build_qrels` turns the judgments into the answer key:

| Output | Rows | Content |
|---|---|---|
| `results/qrels/story_map.csv` | 710 | cluster–query pair → story id + original and resolved grade |
| `results/qrels/qrels_doc.csv` | 2,090 | query_id, iteration (= story id), doc_id, relevance |
| `results/qrels/qrels_doc_grade1.csv` | 2,280 | sensitivity: grade 1 also counts as relevant |
| `results/qrels/qrels_doc_judged.csv` | 2,461 | all judged stories with their grade (for Judged@10) |

Rules: `same_as` links are merged with union-find, the story id is the smallest
cluster id in the group, a merged group takes the maximum grade (0 conflicts on
the current data), and every document of a relevant story is relevant. The 710
judged cluster–query pairs (672 distinct clusters) collapse to **581 stories**
across the 50 queries; median 38 relevant docs per query. Unjudged clusters are simply absent (non-relevant).

**Column names matter:** ir_measures rejects the short `qid`/`rel` aliases and
needs `query_id`, `doc_id`, `relevance` (+ `iteration`). `src/eval/metrics.py`
renames the run files accordingly.

## Base systems

`python -m src.eval.metrics` on the four base systems. `nDCG@10` is over all 50
evaluation queries; the coverage metrics use the core 47 with ≥3 relevant
stories.

| System | nDCG@10 (n=50) | α-nDCG@10 (n=47) | StRecall@10 (n=47) |
|---|---|---|---|
| BM25 (S1) | 0.888 | 0.559 | 0.389 |
| Dense (S2) | 0.906 | 0.546 | 0.364 |
| Cross-encoder (S3) | 0.921 | 0.595 | 0.423 |
| Hybrid (S4) | 0.931 | 0.577 | 0.401 |

This is the project's central observation: relevance is high (0.89–0.93) while
story recall is low (0.36–0.43). The rerankers and the full grid are in P8.

## Rerankers

Pre-registered before the grid was run (constants live in `src/rerank/tune.py`):

| Constant | Value | Rationale |
|---|---|---|
| Story cap threshold | 0.8 | same value as the clustering threshold, fixed in advance |
| Outlet cap default | m = 2 | allows a second angle from one outlet; m = 1 and m = 3 are the ablation |
| λ grid | 0, 0.1, 0.25, 0.5, 1.0 | fixed grid; the full curve is saved |
| λ selection | max mean `Earliest@10` over the four base systems, subject to `a-nDCG@10 >= lambda=0 - 0.05`; ties → smaller λ | earliness is meant to surface the original report, so it is not tuned for α-nDCG |

**m is not tuned; only λ is.** Ten pilot queries cannot support two tuned
parameters, so m is reported as an ablation grid with m = 2 as the pre-specified
default. This is a deviation from the plan, which said to tune both.

### Main results

All four systems × seven methods. `nDCG@10` and `Judged@10` use all 50
evaluation queries; the coverage metrics use the **core 47** queries with ≥3
relevant stories (E17, E23 and E30 have 2, so a coverage metric is not
meaningful there). Full CSV: `results/metrics/reranked_metrics.csv`.

| System | Method | nDCG@10 (n=50) | a-nDCG@10 (n=47) | StRecall@10 (n=47) | Redundancy@10 (n=47) | Judged@10 (n=50) |
|---|---|---|---|---|---|---|
| bm25 | none | 0.888 | 0.559 | 0.389 | 0.623 | 0.994 |
| bm25 | story_cap | 0.740 | 0.715 | 0.691 | 0.218 | 0.913 |
| bm25 | outlet_cap_m1 | 0.894 | 0.563 | 0.392 | 0.623 | 0.994 |
| bm25 | outlet_cap_m2 | 0.888 | 0.561 | 0.391 | 0.621 | 0.994 |
| bm25 | outlet_cap_m3 | 0.888 | 0.559 | 0.389 | 0.623 | 0.994 |
| bm25 | earliness | 0.888 | 0.559 | 0.389 | 0.623 | 0.994 |
| bm25 | combo | 0.735 | 0.710 | 0.683 | 0.216 | 0.908 |
| dense | none | 0.906 | 0.546 | 0.364 | 0.647 | 0.990 |
| dense | story_cap | 0.737 | 0.691 | 0.635 | 0.235 | 0.923 |
| dense | outlet_cap_m1 | 0.906 | 0.545 | 0.364 | 0.649 | 0.990 |
| dense | outlet_cap_m2 | 0.906 | 0.546 | 0.364 | 0.647 | 0.990 |
| dense | outlet_cap_m3 | 0.906 | 0.546 | 0.364 | 0.647 | 0.990 |
| dense | earliness | 0.906 | 0.546 | 0.364 | 0.647 | 0.990 |
| dense | combo | 0.736 | 0.688 | 0.630 | 0.235 | 0.921 |
| crossencoder | none | 0.921 | 0.595 | 0.423 | 0.630 | 0.986 |
| crossencoder | story_cap | 0.763 | 0.742 | 0.699 | 0.218 | 0.920 |
| crossencoder | outlet_cap_m1 | 0.933 | 0.607 | 0.437 | 0.630 | 0.992 |
| crossencoder | outlet_cap_m2 | 0.923 | 0.597 | 0.428 | 0.630 | 0.988 |
| crossencoder | outlet_cap_m3 | 0.921 | 0.595 | 0.423 | 0.630 | 0.986 |
| crossencoder | earliness | 0.921 | 0.595 | 0.423 | 0.630 | 0.986 |
| crossencoder | combo | 0.767 | 0.747 | 0.708 | 0.218 | 0.924 |
| hybrid | none | 0.931 | 0.577 | 0.401 | 0.632 | 0.992 |
| hybrid | story_cap | 0.781 | 0.742 | 0.693 | 0.243 | 0.941 |
| hybrid | outlet_cap_m1 | 0.932 | 0.578 | 0.397 | 0.632 | 0.990 |
| hybrid | outlet_cap_m2 | 0.932 | 0.580 | 0.403 | 0.632 | 0.992 |
| hybrid | outlet_cap_m3 | 0.930 | 0.578 | 0.401 | 0.632 | 0.992 |
| hybrid | earliness | 0.931 | 0.577 | 0.401 | 0.632 | 0.992 |
| hybrid | combo | 0.782 | 0.744 | 0.695 | 0.243 | 0.942 |

* The story cap roughly doubles story recall (0.36–0.42 → 0.63–0.70) and cuts
  redundancy by two thirds (0.62–0.65 → 0.22–0.24), at a cost of 0.15–0.17
  nDCG. Part of the nDCG cost is by construction: every copy of a relevant story
  counts as a relevant document, so removing copies removes "relevant"
  documents from the top 10. α-nDCG, the metric this project argues for, rises.
* The outlet cap alone changes almost nothing at every m (StRecall ±0.005): ten
  outlets can carry one identical text, so capping hosts does not remove story
  redundancy. This is the direct evidence for the "many outlets, one story"
  claim. m = 1 is occasionally a hair better than m = 2/3 on nDCG (bm25 0.894,
  crossencoder 0.933) but never moves coverage.
* The combo equals story cap + outlet cap at λ = 0.
* **EffectiveSources@10: raw estimate −0.44, not significant after correction.**
  The pooled Δ is −0.44 with an uncorrected 95 % CI of −0.85 … −0.05, but
  Holm p = 0.93 across the metric family. The correction is conservative with
  many comparisons, so we report **no detectable change after correction** while
  noting that the raw direction is negative — this is not evidence of no
  effect. Story diversity and source diversity are different things; the
  project measures both.

### Statistics

Paired t-tests on per-query differences, bootstrap 95 % CIs (10,000 resamples),
Holm correction per metric family, and a paired randomization test (10,000 sign
flips). **Unit of analysis:** the pooled rows average each query's difference
over the four systems first, so `n` is the number of queries (50 or 47), not
4 × 50 independent observations. Per-system rows are in
`results/metrics/stats_tests.csv`.

| Comparison (pooled over systems) | Δ | 95 % CI | Holm p |
|---|---|---|---|
| story cap vs base, α-nDCG@10 (n=47) | +0.153 | +0.120 … +0.187 | < 0.001 |
| story cap vs base, StRecall@10 (n=47) | +0.285 | +0.239 … +0.332 | < 0.001 |
| story cap vs base, Redundancy@10 (n=47) | −0.404 | −0.461 … −0.349 | < 0.001 |
| story cap vs base, Earliest@10 (n=47) | +0.144 | +0.085 … +0.207 | 0.0008 |
| story cap vs base, nDCG@10 (n=50) | −0.156 | −0.208 … −0.106 | < 0.001 |
| outlet cap m=2 vs base, any metric | ≈ 0 | crosses 0 | 1.0 |
| combo vs base, α-nDCG@10 (n=47) | +0.153 | +0.119 … +0.187 | < 0.001 |

There is **no detectable difference** between the four retrievers on any metric
(each vs BM25, Holm p ≥ 0.43; CIs cross zero). Non-significance is not
equivalence: with 50 queries the test cannot rule out small differences. The
reranking effect is an order of magnitude larger than the retriever differences.

### RQ3: when is the trade favourable?

Define "free" as **the α-nDCG gain exceeding the nDCG loss**. The story cap
costs nDCG at every event size, so "free" never means zero cost. Effect of the
cap by event size (mean over systems; `n_stories` is the number of relevant
stories after the `same_as` merge):

| Relevant stories | nDCG base → cap | α-nDCG base → cap | StRecall base → cap |
|---|---|---|---|
| 2 (3 queries, exploratory) | 0.927 → 0.466 | 0.775 → 0.599 | 0.750 → 0.750 |
| 3–5 | 0.831 → 0.532 | 0.517 → 0.617 | 0.434 → 0.815 |
| 6–10 | 0.929 → 0.856 | 0.589 → 0.748 | 0.409 → 0.668 |
| > 10 | 0.957 → 0.858 | 0.583 → 0.783 | 0.317 → 0.557 |

The 2-story row is **exploratory**: only E17, E23 and E30, and they are outside
the 47-query core. With that caveat, the pattern is that the cap is harmful for
2-story events (both metrics fall: there is no other story to fill the freed
slots) and favourable from 6 stories up, where the α-nDCG gain (0.16–0.20)
exceeds the nDCG loss (0.07–0.10). The per-query scatter
(`results/figures/fig_tradeoff.png`) shows the same shape: **81 % of the 200
query–system points are above zero on α-nDCG** (about three in five lose some
nDCG, a third lose none), so only 46 % sit strictly in the upper-left quadrant.
The two-story events sit in the lower-left (both metrics fall); the broad
events mostly gain — median +0.16, up to +0.55 α-nDCG — for a small nDCG cost.

By query style (mean over systems): entity queries start higher on nDCG
(0.958 vs 0.865) and end slightly higher after the cap (0.788 vs 0.722);
α-nDCG gains are similar (entity +0.14, descriptive +0.12). The cap does not
favour one style.

### Error analysis

| Kind | System | Query | Stories | ΔnDCG | Δα-nDCG | ΔStRecall |
|---|---|---|---|---|---|---|
| success | hybrid | E51 | 11 | −0.073 | +0.555 | +0.636 |
| success | bm25 | E42 | 10 | −0.078 | +0.546 | +0.700 |
| success | dense | E46 | 13 | 0.000 | +0.533 | +0.538 |
| failure | bm25 | E17 | 2 | −0.780 | −0.472 | −0.500 |
| failure | dense | E18 | 3 | −0.780 | −0.182 | 0.000 |
| failure | dense | E17 | 2 | −0.780 | −0.504 | −0.500 |

Successes are broad events (10–13 stories) where the cap fills the list with
other angles; the failures are the narrowest events — E17 (2 stories, under two
systems) and E18 (3 stories) — where it empties the list. E17 is the clearest
failure and would be excluded by a deployment that checks event breadth before
capping.

### Latency

| Component | Device | Median |
|---|---|---|
| BM25 (S1) | GPU (L40S) | 0.95 ms |
| Dense (S2) | GPU (L40S) | 15.8 ms |
| Cross-encoder (S3) | GPU (L40S) | 125.8 ms |
| Hybrid RRF (S4) | GPU (L40S) | 17.0 ms |
| Story cap | CPU | 14.2 ms |
| Outlet cap (m=2) | CPU | 0.63 ms |
| Earliness | CPU | 14.9 ms |
| Combo | CPU | 21.6 ms |
| Cross-encoder | CPU | 1345 ms |

Base systems are median-of-5 on the GPU (`results/runs/latency.csv`); the
rerankers are timed on the evaluation queries (200 query-system pairs); the CPU
cross-encoder is a 10-query sample. The story cap costs ~14 ms/query on CPU
(exact-Jaccard grouping of 50 candidates) and needs no GPU, so the fix is
deployable next to any retriever.

## Figures

The main result: the story cap roughly doubles story recall and cuts
redundancy, while the outlet cap changes nothing.

![Main results](results/figures/fig_main.png)

The per-query trade-off: 81 % of the points gain α-nDCG; about three in five
lose some nDCG and a third lose none. The two-story events (darkest) fall on
both axes.

![Trade-off](results/figures/fig_tradeoff.png)

| Figure | File | What it shows |
|---|---|---|
| Main results | `results/figures/fig_main.png` | nDCG, α-nDCG, StRecall per system × method |
| Trade-off | `results/figures/fig_tradeoff.png` | ΔnDCG vs Δα-nDCG per query, coloured by event size |
| Event size | `results/figures/fig_event_size.png` | coverage before/after the cap by number of relevant stories |
| Query style | `results/figures/fig_style.png` | entity vs descriptive interaction |
| Oracle gap | `results/figures/fig_oracle.png` | base vs online cap vs oracle cap StRecall |

All figures are 300 dpi and regenerate with `python -m src.eval.analysis`.

## Deviations and known limitations

### Deviations from the design document

1. **Cross-encoder base.** The document specifies S3 reranking the top-100 of
   **dense (S2)**. The final system reranks the **BM25 (S1)** top-100. Reason:
   the judged pool was built with the BM25 base, and reranking dense pulls more
   unjudged clusters into the top 10 under the story cap — 53 unjudged slots
   (10.8 % of top-10 slots, 51 clusters) versus 43 (8.8 %, 42 clusters) with
   BM25. Unjudged documents count as non-relevant, so the dense base would
   depress S3's capped scores without new judging. `run_all.py --ce-base dense`
   implements the document's setting if a small pooling round is run later.
2. **Story-cap similarity.** The document says MinHash over title + first 800
   characters; the final implementation uses exact Jaccard on 5-gram shingle
   sets over the same text. Reason: the LSH banding reported below finds only
   about 40 % of pairs at similarity 0.8, so MinHash would silently miss copies;
   exact Jaccard is affordable on a 50-candidate list.
3. **Outlet-cap range.** The document specifies "at most 1–2 articles per
   hostname". The final analysis reports **m = 1, 2, 3** with **m = 2** as the
   pre-specified default; m = 3 lies outside the document's range and is an
   ablation.
4. **Query set.** The document plans 60 queries (10 pilot + 50 evaluation). The
   final set contains 70 authored queries: the 60 active plus **10 reserves**,
   and 8 evaluation queries were **replaced by E51–E58** (two promoted reserves
   and six new events) after the first annotation round; 8 were dropped and one
   reserve was retired. The evaluation set is still 50 queries.
5. **Judgment count.** The document estimates ~900 decisions (750 evaluation +
   150 pilot). The final pool is **829 main judgments** (718 candidates + 111
   replacement rows) plus **150 double-judged**, i.e. 979 decisions; the pilot
   judgments are separate.
6. **Pilot pool.** The document says all four systems are run before judging; the
   **pilot** pool used S1/S2 only (it is used only for tuning). The final pool
   used S1–S4 as specified.

Five usable reserves remain (R02, R04, R06, R08, R09). R01 and R05 repeat events
that failed the ≥3-story rule as E38 and E44, and R10 was retired as a
near-duplicate of the active E39.

### Additions not in the design document

- Metrics added: **Judged@10**, **EffectiveSources@10**, **EarliestRank**.
- **Coverage metrics on the 47-query core** (α-nDCG, story recall, redundancy);
  nDCG uses all 50. The document does not say which queries each metric covers.
- A **seed blocklist** for template pages (price pages, "Today in History",
  betting odds, gift guides), applied to seed selection only.

### Validation from the design document

- **Cohen's κ:** done, **κ = 0.817** (quadratic 0.905, 90.7 % agreement) on 150
  independently double-judged rows. The first double pass returned κ = 1.000 and
  was discarded as not independent; the reported value is from the blind re-run.
- **Grade-1 ambiguity rate:** **20.9 %** of the 829 main judgments (173 are
  grade 1). Under grade 1 every one of the 50 queries has at least three
  relevant stories, so the sensitivity is read on **all 50 queries** (the main
  table's coverage metrics use the 47-query core; its base α-nDCG values there
  are 0.559 / 0.546 / 0.595 / 0.577). Values below are n = 50:

  | System | nDCG base → grade 1 | α-nDCG base → grade 1 | nDCG cap → grade 1 | α-nDCG cap → grade 1 |
  |---|---|---|---|---|
  | BM25 | 0.888 → 0.955 | 0.576 → 0.590 | 0.740 → 0.858 | 0.712 → 0.784 |
  | Dense | 0.906 → 0.973 | 0.557 → 0.570 | 0.737 → 0.843 | 0.682 → 0.750 |
  | Cross-encoder | 0.921 → 0.981 | 0.600 → 0.607 | 0.763 → 0.884 | 0.730 → 0.803 |
  | Hybrid | 0.931 → 0.980 | 0.595 → 0.588 | 0.781 → 0.895 | 0.735 → 0.802 |

  The cap's α-nDCG gain grows under grade 1 (BM25 +0.136 → +0.194) and its nDCG
  cost shrinks (−0.148 → −0.097), so its coverage gain and its relevance cost
  both persist: the conclusions do not depend on how grade 1 is treated.
- **Cluster-precision check (manual):** **done.** 30 groups × 3 randomly chosen
  members per frame, judged by **Md Mehedi Hasan and Olaniyi Moluga**, neither of
  whom built the clustering.
  **96.7 %** (29/30, Wilson 95 % CI 83.3–99.4 %) for the clusters that are
  relevant in the final qrels; **83.3 %** (25/30, CI 66.4–92.7 %) for random
  clusters with ≥3 documents. In the all-clusters frame, four of the five
  failures are single-host template or listing pages (price pages, localized app
  catalogues, a shared Arabic war-page template); the fifth is a multi-outlet
  news cluster that merges a separately written report with AP copies, and it is
  not used in the qrels. The one qrels-frame failure is a 3-document single-host
  cluster with unrelated texts, used as a relevant story by E03 and E52;
  excluding it changes α-nDCG by at most 0.001 and story recall by at most 0.002,
  so no conclusion changes. Limits: two judges, 30 groups per frame, clusters
  with ≥3 documents only; each sheet carries one label per group, so no
  inter-annotator agreement is reported for this check; this measures precision,
  not recall (the LSH limitation covers recall).
- **Latency:** median of 5 runs on the same machine; GPU and CPU reported
  separately.

### Limitations

- **LSH banding.** `MinHashLSH(threshold=0.8, num_perm=128)` makes datasketch
  choose **b = 9, r = 13**, which finds only **~40 %** of pairs at similarity 0.8
  (about 60 % missed; ~93 % found at 0.9). Some near-duplicates stayed in
  separate clusters; the annotators' 139 `same_as` merges partly compensate.
  Re-clustering would change every cluster id and invalidate the judgments, so it
  is left as future work (fix: explicit b/r, e.g. b = 32, r = 4). The online
  story cap does not use LSH for this reason.
- **publish_date noise.** Measured on the 170,781 articles: **9.3 %** have a
  missing or implausible publication date (missing 0.04 %, publish after crawl
  1.9 %, the rest more than 30 days before the crawl). The design document's 6 %
  is too low for this sample. `warc_date` is the fallback.
- **19 of 24 months** have an evaluation query; 2023-02, 2023-06, 2023-11,
  2024-03 and 2024-10 are unused.
- **Single main grader:** all 829 main rows by one person; reliability comes from
  the 150-row independent second pass.
- **Earliness null result:** the document's tuning was done (grid {0, 0.1, 0.25,
  0.5, 1.0} on the pilot); the curve is flat and the pre-registered rule selects
  λ = 0, because publication dates are day-granular and copies share the day.
- **Unjudged = non-relevant:** the pool is the top-10 clusters of the four
  systems; `Judged@10` quantifies the coverage (base ≥ 0.986, cap ≥ 0.908).
- **Story definition aligned with the cap (circularity):** the metric and the cap
  use the same near-duplicate notion, so part of the small oracle gap
  (0.04–0.06 story recall) is by construction.
- **The 2-story bucket is exploratory:** only E17, E23 and E30, outside the core.
- **Wire-story fragmentation:** some stories split into single-article clusters;
  `same_as` merges record this and the qrels use the merged story ids.
- **EffectiveSources@10:** the raw estimate under the cap is −0.44 (uncorrected
  CI −0.85 … −0.05) but Holm p = 0.93, so it is reported as no detectable change.

## Generative AI statement

We used AI assistants during this project. The AI drafted the pilot queries
(P01–P10) and the wording of E51–E58, which a teammate reviewed and approved;
wrote the annotation guide; reviewed drafts of the design document and provided
written feedback — the team wrote all design-document text and drew the
architecture figure; and co-wrote the helper and analysis scripts
(query checks, κ and story-count scripts, sheet merge and reset scripts, seed
selection, the qrels builder, and the retrieval, reranker, metrics and
statistics code).

The team wrote the first draft of the design document, made all relevance
judgments without AI assistance, and reviewed, edited and ran all AI-assisted
text and code.

## Licence and citations

Code: MIT licence (see `LICENSE`), © 2026 Uju Nwokeji, Md Mehedi Hasan and
Olaniyi Moluga. Data: article text is **not redistributed** (see the Infini-News
terms); only the manifest and the download code ship with the repo. Models and
libraries keep their own licences (MiniLM / Sentence-BERT, e5, the MS MARCO
cross-encoder, bm25s, ir_measures, datasketch, PyTorch) — check each model card
and package licence before reuse.

Cite: Infini-News (arXiv:2605.18337), Sentence-BERT/MiniLM (arXiv:1908.10084),
e5 (arXiv:2212.03533), the MS MARCO cross-encoder (arXiv:1901.04085), bm25s
(arXiv:2407.03618) and ir_measures (ECIR 2022,
doi:10.1007/978-3-030-99739-7_38).
