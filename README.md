# AIR26 — Many Outlets, One Story

Course project for **Advanced Information Retrieval (TU Graz, WS 2026/27)**.

News search returns many copies of the same wire story, so a ranked list can look
diverse while covering one story. This project builds a time-scoped test
collection from the Infini-News (CC-News) corpus, groups near-duplicate articles
into story clusters, judges relevance at the event level, and compares BM25,
bi-encoder, cross-encoder and hybrid retrieval on classic relevance **and**
coverage metrics. It then tests cheap rerankers (story cap, outlet cap,
earliness prior) that trade a little relevance for better coverage.

The submitted design document is in `docs/design_document.pdf` (add it before
submission).

## Status

- [x] Design document submitted (3 A4 pages)
- [x] Environment + GitHub repo
- [x] P1 preprocessing: **170,781 docs** in 24 monthly files
- [x] P2 story clustering: 124,409 clusters (7,939 cross-host)
- [x] P3 pilot queries (10) + seed helper
- [x] P4 BM25 + dense on the 3 smoke-test months (BM25 ~0.4 ms, dense ~12 ms)
- [x] P5 candidate pool + annotation sheets (**138 candidates**, 30 double)
- [x] P5 pilot judgments + κ: **κ = 0.935** (quadratic 0.977), 96.7 % agreement, 29/30 pairs
- [x] P5 pilot pass: **9/10 events** have ≥3 relevant stories (plan needs ≥8/10); P01 is the only failure
- [x] P6 S1-S4 on the 10 pilot queries: seed hit 9/10 BM25 & cross-encoder, 10/10 dense & hybrid
- [x] P6 tooling: S3/S4 + 24-month runner + richness seed shortlist (192 seeds)
- [x] P6 query allocation: 50 queries over 19 months, 25 entity / 25 descriptive (`queries/query_allocation.csv`)
- [x] P6 50 evaluation queries + 10 reserve written and checked (`scripts/check_queries.py`)
- [x] P6 S1–S4 on all 60 active queries: 6,000 rows/system, seed hit 95 % BM25/S3, 100 % dense/hybrid
- [x] P7 final pool: 718 candidates + 150 double; 8 weak queries replaced by **E51–E58**
- [x] P7 annotation: **829 main + 150 double** graded; κ = **0.817** (quadratic 0.905)
- [x] P7 coverage: **47/50** queries with ≥3 relevant stories (E17, E23, E30 have 2)
- [x] P7 qrels: 710 clusters → **581 stories**, **2,090 relevant docs**, 47/50 queries
- [x] P9 preview: base systems evaluated; story cap raises StRecall 0.42 → 0.70 (nDCG 0.89 → 0.74)
- [x] P8 rerankers: story cap, outlet cap (m=1/2/3), earliness (null), combo; oracle + dedup ablations
- [x] P9 statistics (paired tests, bootstrap CI, Holm, randomization), RQ3 splits, error analysis, figures, latency
- [ ] packaging: README final, design-document update, slides

## Repository layout

```
config/default.yaml        paths, filters, clustering parameters
data/manifest.csv          24-shard sample (one shard per month, 2023-01–2024-12)
data/processed/            gitignored: docs_*, clusters_*, stats
src/data/common.py         manifest, paths, normalisation, shingles
src/data/preprocess.py     P1: filter shards into monthly docs parquet
src/data/cluster.py        P2: exact + MinHash/LSH clustering per month
src/queries/select_seeds.py P3 helper: ranked seed clusters for query authoring
src/queries/build_candidates.py P5: top-10 clusters per system, union, cap 15
src/queries/make_sheets.py P5: annotation sheets, collect judgments
src/queries/validate_judgments.py P5: structural/grade checks
src/queries/kappa.py       P5: Cohen's κ (unweighted + quadratic)
src/retrieval/bm25.py      S1: BM25 index per month (bm25s)
src/retrieval/dense.py     S2: MiniLM embeddings + cosine search
src/retrieval/crossencoder.py S3: cross-encoder reranking of the BM25 top-k
src/retrieval/hybrid.py    S4: Reciprocal Rank Fusion of BM25 + dense
src/retrieval/run_all.py   month-scoped runs for S1-S4, latency, seed check
scripts/00_setup.sh        check env, create folders
scripts/01_preprocess.sh   run P1
scripts/02_cluster.sh      run P2
scripts/03_seeds.sh        build queries/seed_candidates.csv
scripts/04_retrieval.sh    run P4 on the pilot queries
scripts/05_pool.sh         P5 candidate pool + sheets
scripts/05_kappa.sh        P5 validate + κ
scripts/06_seeds_full.sh   P6 richness-ranked seed shortlist (24 months)
scripts/07_retrieval_full.sh P6 S1-S4 on all active queries, 24 months
scripts/08_pool_final.sh    P7 final pool (S1-S4) + final annotation sheets
src/retrieval/embed_all.py  precompute MiniLM embeddings for all 24 months
tests/test_common.py       smoke tests
tests/test_retrieval.py    RRF fusion + seed richness tests
```

## Data

- Source: [ruggsea/infini-news-corpus](https://huggingface.co/datasets/ruggsea/infini-news-corpus)
  (CC-News derived), paper arXiv:2605.18337.
- Sample: 24 parquet shards, one per month, 2023-01–2024-12.
- Raw rows 565,515 → **170,781 English articles** after the filters
  (language `eng`, 300–20,000 chars, HTTP 200).
- **Article text is not redistributed.** The repo ships only the manifest and
  the download script. The derived metadata is used under the dataset terms.

## Setup

```bash
ssh artemis
conda activate air26          # torch 2.6+cu124, sentence-transformers, bm25s, datasketch, ir_measures
cd ~/air26-news-coverage
bash scripts/00_setup.sh
```

If the cache with the 24 shards is not present, P1 downloads missing shards from
Hugging Face (`--download`). Override the cache location with `CACHE_DIR=...`.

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

The cross-encoder is ~10x denser retrieval because it scores 100 query-document
pairs per query; the hybrid number includes both base runs plus fusion.

## Pilot evaluation (P5)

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

## Multi-month notes

Each query is retrieved **only from its own month's pool**. Clustering is done
per month; never merge clusters across months. The design document's
"3-shard pilot (22,613 articles)" is a separate feasibility sample of three
shards from one month; the 24-month run is the evaluation corpus.

## Qrels (P7)

`python -m src.eval.build_qrels` turns the judgments into the answer key:

| Output | Rows | Content |
|---|---|---|
| `results/qrels/story_map.csv` | 710 | cluster → story id + original and resolved grade |
| `results/qrels/qrels_doc.csv` | 2,090 | query_id, iteration (= story id), doc_id, relevance |
| `results/qrels/qrels_doc_grade1.csv` | 2,681 | sensitivity: grade 1 also counts as relevant |

Rules: `same_as` links are merged with union-find, the story id is the smallest
cluster id in the group, a merged group takes the maximum grade (0 conflicts on
the current data), and every document of a relevant story is relevant. 710
judged clusters collapse to **581 stories** across the 50 queries; median 38
relevant docs per query. Unjudged clusters are simply absent (non-relevant).

**Column names matter:** ir_measures rejects the short `qid`/`rel` aliases and
needs `query_id`, `doc_id`, `relevance` (+ `iteration`). `src/eval/metrics.py`
renames the run files accordingly.

## Base results (P9 preview)

`python -m src.eval.metrics` on the four base systems (60 queries):

| System | nDCG@10 | α-nDCG@10 | StRecall@10 |
|---|---|---|---|
| BM25 (S1) | 0.888 | 0.576 | 0.416 |
| Dense (S2) | 0.906 | 0.557 | 0.382 |
| Cross-encoder (S3) | 0.921 | 0.600 | 0.438 |
| Hybrid (S4) | 0.931 | 0.595 | 0.427 |

This is the project's central observation in one table: relevance is high
(0.89–0.93) while story recall is low (0.38–0.44). A first story-cap preview on
BM25 (top-50 candidates, exact-Jaccard grouping) moves the trade-off:

| Metric | BM25 base | BM25 + story cap |
|---|---|---|
| nDCG@10 | 0.888 | 0.740 |
| α-nDCG@10 | 0.576 | 0.712 |
| StRecall@10 | 0.416 | 0.700 |
| Distinct relevant stories in top-10 | 2.50 | 4.17 |

Coverage more than doubles at a relevance cost of ~0.15 nDCG. The full grid
(outlet cap, earliness, λ tuning on the pilot) is P8.

## Rerankers (P8)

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

All four systems × seven methods. `nDCG@10` uses all 50 evaluation queries;
the coverage metrics use the **core 47** queries with ≥3 relevant stories
(E17, E23 and E30 have 2, so a coverage metric is not meaningful there).
`Judged@10` uses all 50. The full CSV is `results/metrics/reranked_metrics.csv`.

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

* The story cap roughly doubles story recall (0.36–0.42 → 0.64–0.70) and cuts
  redundancy by two thirds (0.62–0.65 → 0.22–0.24), at a cost of 0.14–0.17
  nDCG. Part of the nDCG cost is by construction: every copy of a relevant story
  counts as a relevant document, so removing copies removes "relevant"
  documents from the top 10. α-nDCG, the metric this project argues for, rises.
* The outlet cap alone changes almost nothing at every m (StRecall ±0.005): ten
  outlets can carry one identical text, so capping hosts does not remove story
  redundancy. This is the direct evidence for the "many outlets, one story"
  claim. m = 1 is occasionally a hair better than m = 2/3 on nDCG (bm25 0.894,
  crossencoder 0.933) but never moves coverage.
* The combo equals story cap + outlet cap at λ = 0.

### Statistics

Paired t-tests on per-query differences, bootstrap 95 % CIs (10,000 resamples),
Holm correction per metric family, and a paired randomization test (10,000 sign
flips). Full table: `results/metrics/stats_tests.csv`.

| Comparison (mean over 4 systems) | Δ | 95 % CI | Holm p |
|---|---|---|---|
| story cap vs base, α-nDCG@10 (core) | +0.15 | +0.10 … +0.20 | < 0.001 |
| story cap vs base, StRecall@10 (core) | +0.29 | +0.22 … +0.35 | < 0.001 |
| story cap vs base, Redundancy@10 (core) | −0.40 | −0.47 … −0.34 | < 0.001 |
| story cap vs base, nDCG@10 (all) | −0.16 | −0.21 … −0.11 | < 0.001 |
| outlet cap m=2 vs base, any coverage metric | ≈ 0 | −0.00 … +0.01 | 1.0 |
| dense / cross-encoder / hybrid vs BM25, any metric | small | crosses 0 | ≥ 0.43 |

The retriever choice is **not** significant on these metrics with 50 queries;
the reranking choice is. That is consistent with the project's framing: the
coverage problem is not solved by picking a better retriever.

### RQ3: when is the trade free?

Effect of the story cap by event size (mean over systems; `n_stories` is the
number of relevant stories after the `same_as` merge):

| Relevant stories | nDCG base → cap | α-nDCG base → cap | StRecall base → cap |
|---|---|---|---|
| 2 (3 queries) | 0.927 → 0.466 | 0.775 → 0.599 | 0.750 → 0.750 |
| 3–5 | 0.831 → 0.532 | 0.517 → 0.617 | 0.434 → 0.815 |
| 6–10 | 0.929 → 0.856 | 0.589 → 0.748 | 0.409 → 0.668 |
| > 10 | 0.957 → 0.858 | 0.583 → 0.783 | 0.317 → 0.557 |

The trade is **harmful for 2-story events** (both nDCG and α-nDCG fall: there
is no other story to fill the freed slots) and **favourable from 6 stories up**,
where α-nDCG gains 0.16–0.20 for a 0.07–0.10 nDCG cost. This is the predicted
interaction from the design document, and the per-query scatter
(`results/figures/fig_tradeoff.png`) shows the same shape.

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
other angles; failures are the narrow events (2–3 stories) where it empties the
list. E17 (2 stories) is the clearest failure and would be excluded by a
deployment that checks event breadth before capping.

### Latency

| Component | Device | Median |
|---|---|---|
| BM25 (S1) | GPU (L40S) | 0.93 ms |
| Dense (S2) | GPU (L40S) | 14.45 ms |
| Cross-encoder (S3) | GPU (L40S) | 126.8 ms |
| Hybrid RRF (S4) | GPU (L40S) | 16.1 ms |
| Story cap | CPU | 12.3 ms |
| Outlet cap (m=2) | CPU | 0.65 ms |
| Earliness | CPU | 12.8 ms |
| Combo | CPU | 19.5 ms |
| Cross-encoder | CPU | 1217 ms |

Base systems are median-of-5 on the GPU (`results/runs/latency.csv`); the
rerankers are timed here on the evaluation queries (200 query-system pairs); the
CPU cross-encoder is a 10-query sample. The story cap costs ~12 ms/query on CPU
(exact-Jaccard grouping of 50 candidates) and needs no GPU, so the fix is
deployable next to any retriever.

### Earliness is a null result on this sample

Every λ in the grid gives identical numbers, and the pre-registered rule selects
**λ = 0** (flat curve, tie → smaller λ). Cause: `publish_date` is day-granular
and syndicated copies of a story are published the same day, so `age = 0` and
`earliness = 1.0` for every candidate (measured: 0.0 % of candidates have
earliness < 1). A day-granular earliness prior cannot act inside a
one-crawl-batch pool. The metric `Earliest@10` still varies (0.675 on the pilot)
because it compares stories, not copies. Future work: sub-day timestamps, or a
cross-story earliness defined against the earliest candidate in the list.

### Oracle gap

| System | Online story cap StRecall | Oracle story cap StRecall | Gap |
|---|---|---|---|
| BM25 | 0.700 | 0.736 | 0.036 |
| Dense | 0.637 | 0.698 | 0.061 |
| Cross-encoder | 0.707 | 0.747 | 0.040 |
| Hybrid | 0.692 | 0.742 | 0.050 |

The online near-duplicate detection recovers most of the oracle's coverage; the
residual gap is the cost of not knowing the true clusters. `dedup_earliest`
(one document per cluster at index time) matches the oracle almost exactly.
Both ablations are written to `results/runs_oracle/` and `results/runs_dedup/`
and are never mixed into the main table.

### Judged@10

Base runs: 0.986–0.994. Story cap and combo: **0.908–0.941**, above the 90 %
threshold, so no third pooling round is needed. The drop is expected: the cap
promotes documents from ranks 11–50 into the top 10, and only the top-10
clusters of each system were judged. Those unjudged documents count as
non-relevant, which mildly penalises the rerankers; the true coverage gain is
therefore if anything slightly larger than reported.

## Full run (P6): 60 queries, 24 months

`scripts/07_retrieval_full.sh --strict` ran S1–S4 on the 10 pilot + 50
evaluation queries (60 active; the 10 reserves are not run), each query against
its own month's pool. Output: **6,000 rows per system** (60 × top-100).

| System | Seed in top-100 | Median latency | Median seed rank |
|---|---|---|---|
| BM25 (S1) | 95 % (57/60) | 0.86 ms | 3 |
| Dense (S2) | 100 % (60/60) | 12.0 ms | 5 |
| Cross-encoder (S3) | 95 % (57/60) | 117.1 ms | 3 |
| Hybrid RRF (S4) | 100 % (60/60) | 13.1 ms | 3 |

Three queries miss the seed for BM25 and the cross-encoder: P09 (Belichick,
BM25 rank 305) and two descriptive queries whose seeds sit outside the top-100.
That is the 80 % threshold doing its job, not a bug. Top-10 overlap between
systems is 35–67 %, so the four lists really differ.

The 0.4 ms BM25 figure in the pilot table above is the 3-month pilot; the full
24-month run is 0.86 ms (larger monthly pools).

## Final annotation (P7) — done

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

## Deviations and known limitations

Tracked in `projectIdeas/12_implementation_plan.md` §0 (reserve queries,
S1/S2-only pilot pool, 1,080 judgment decisions, midterm timing). Copy that list
here before the final submission.

- Some wire stories fragment into several single-article clusters (e.g. the
  Hunter Biden plea and the Fed explainer in the pilot). The annotation
  `same_as` field records these; resolving them into one canonical `story_id`
  is deferred to **G4 (07.12)**, before the evaluation qrels are built.
- The seed blocklist was extended after "Today in History" columns and
  "Playoffs and Super Bowl Odds" pages survived the first filter and scored
  high on richness (they share boilerplate titles, not an event). Re-run
  `scripts/03_seeds.sh`/`06_seeds_full.sh` after changing the blocklist.
- The pilot candidate pool is built from **S1/S2 only**. It is used only to
  tune the reranker settings; the final pool uses S1–S4 and is never used for
  the pilot κ.
- **Cross-encoder input (open).** The design document says S3 reranks the
  top-100 of **S2 (dense)**; the code reranks the top-100 of **BM25**
  (`src/retrieval/crossencoder.py`, `--base bm25`). Pick one and align code or
  document. The pilot numbers above were produced with the BM25 base.
- **Pool size (open).** The design document estimates ~900 cluster decisions
  (750 evaluation + 150 pilot). The actual final pool is **718 evaluation +
  150 double-judged = 868 decisions**, and the 10 pilot queries are not in the
  final pool. Update the document's estimate or cite the real count.
- **Reserve duplicates (open).** `R01` is an exact duplicate of `E38` (same seed
  cluster `2023-03-C00091`, text similarity 1.00) and `R10` is a near-duplicate
  of `E39` (0.81). Replace or re-seed them before using the reserves.
- **Query months.** The 50 evaluation queries cover **19** of the 24 months
  (not 22 as an earlier draft said). Five months have no evaluation query:
  **2023-06, 2023-11, 2024-01, 2024-03, 2024-10**; the remaining reserves do not
  cover them either. State the 19/24 coverage as a limitation.
- **Coverage metrics on 47 queries.** α-nDCG and cluster recall run on the 47
  queries with ≥3 relevant stories, with a sensitivity check on all 50; nDCG
  uses all 50. E17, E23 and E30 have 2 stories, and five queries sit at exactly
  3 with no spare.
- **Replacements were chosen from the judgments, never from system results**, so
  the query set is not biased toward any system.
- **Single main grader.** All 829 main rows were graded by one person; reliability
  comes from the 150-row independent second pass (κ = 0.817).
- **First double pass discarded** (κ = 1.000, not independent); see the
  reliability note above.
- **Reserve quality.** After promotions the reserve set is 8, not 10; `R01`
  duplicates the dropped E38 event and `R10` is a near-duplicate of E39.
- **Story definition and metric alignment (circularity).** The evaluation defines
  a story by near-duplicate text groups (MinHash clusters plus the annotators'
  `same_as` merges), and the story cap removes the same kind of duplicates, so
  the cap is aligned with the metric by design. The small oracle gap (0.04–0.06
  StRecall) is partly that alignment, not only the quality of the online
  detection. The human evidence that the groups really are single stories is the
  cluster-precision check (30 sampled groups × 3 members) in the write-up.
- **Only λ is tuned.** The plan said to tune λ and m on the pilot; m is fixed at
  m = 2 in advance (m = 1 and m = 3 as an ablation) because ten pilot queries
  cannot support two tuned parameters. The λ grid is flat, so the pre-registered
  rule selects λ = 0; earliness is reported as a null result.
- **LSH banding in P2 clustering (known limitation).** `MinHashLSH(threshold=0.8,
  num_perm=128)` makes datasketch choose **b=9, r=13**, which has ~40 % false
  negatives at similarity 0.8: some near-duplicates stayed in separate clusters.
  The annotators' 139 `same_as` merges partly compensate, and the story-level
  qrels use those merges, but the raw cluster counts are slightly inflated.
  Re-clustering now would change every cluster id and invalidate the judgments,
  so it is left as future work; the fix is to pass `b`/`r` explicitly (e.g.
  b=32, r=4) or lower the threshold. The online story cap does **not** use LSH
  for this reason (exact Jaccard on the small candidate list).

## Generative AI statement

AI assistance was used for code scaffolding and debugging, and to draft the
pilot queries (P01–P10). The team wrote the wording of E51–E58, the annotation
guide, the design-document edits and figure, and most analysis and helper
scripts. The team edited, reviewed and ran everything, and a teammate approved
E51–E58. The design document was written without AI support.

## Licence and citations

Code: to be decided with the group (e.g. MIT). Data: see the Infini-News terms;
do not redistribute article text. Cite Infini-News (arXiv:2605.18337),
Sentence-BERT/MiniLM (arXiv:1908.10084), e5 (arXiv:2212.03533), the MS MARCO
cross-encoder (arXiv:1901.04085), bm25s (arXiv:2407.03618) and ir_measures
(ECIR 2022, doi:10.1007/978-3-030-99739-7_38) in the final README.
