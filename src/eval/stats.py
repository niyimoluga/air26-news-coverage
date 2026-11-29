"""Paired significance tests for the per-query metric tables.

Pre-registered plan (design document, statistics section):

* paired t-test on per-query differences (``scipy.stats.ttest_rel``);
* bootstrap 95 % CI of the mean difference (10,000 resamples over queries);
* Holm correction within each metric family;
* paired randomization test (10,000 sign flips) for the key comparisons.

The t-test is used instead of Wilcoxon on purpose: with ~50 paired queries the
mean difference is approximately normal, while the Wilcoxon signed-rank test can
inflate the Type I error rate in IR settings (Urbano, SIGIR 2026).

Comparisons produced by default:

* systems, against BM25:  dense, crossencoder, hybrid;
* rerankers, against the base system:  story_cap, combo, outlet_cap_m2;
* the oracle and dedup ablations against the online story cap.

Pooled rows (``pooled_story_cap_vs_none`` …) average each query's difference
over the four systems first, so the unit of analysis is the query, not the
query-system pair.

Coverage metrics are also tested on the 47-query core subset.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from scipy import stats

from ..data.common import resolve

COVERAGE_METRICS = ("a-nDCG@10", "StRecall@10", "Redundancy@10",
                    "EffectiveSources@10", "Earliest@10")
ALL_METRICS = ("nDCG@10",) + COVERAGE_METRICS
N_BOOT = 10_000
N_PERM = 10_000
SEED = 42


def paired_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> dict:
    """Paired t-test + bootstrap CI + randomization test for mean(a - b)."""
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    diff = a - b
    n = len(diff)
    if n < 3:
        return {"n": n, "mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "t_p": np.nan, "perm_p": np.nan}

    t_stat, t_p = stats.ttest_rel(a, b)

    rng = np.random.default_rng(seed)
    boot = rng.choice(diff, size=(n_boot, n), replace=True).mean(axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = np.abs((signs * diff).mean(axis=1))
    perm_p = float((perm_means >= abs(diff.mean())).mean())

    return {
        "n": n,
        "mean_diff": float(diff.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "t_p": float(t_p),
        "perm_p": perm_p,
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def _pivot(per_query: pd.DataFrame, metric: str, subset_ids: set[str] | None) -> pd.DataFrame:
    frame = per_query
    if subset_ids is not None:
        frame = frame[frame["query_id"].isin(subset_ids)]
    return frame.pivot_table(index="query_id", columns=["system", "method"], values=metric)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-query", default="results/metrics/reranked_metrics_per_query.csv")
    parser.add_argument("--qrels", default="results/qrels/qrels_doc.csv")
    parser.add_argument("--core-min-stories", type=int, default=3)
    parser.add_argument("--oracle-per-query", default="results/metrics/oracle_metrics_per_query.csv")
    parser.add_argument("--dedup-per-query", default="results/metrics/dedup_metrics_per_query.csv")
    parser.add_argument("--out", default="results/metrics/stats_tests.csv")
    args = parser.parse_args()

    frames = [pd.read_csv(resolve(args.per_query), dtype={"query_id": str})]
    for path, label in ((args.oracle_per_query, "oracle_story_cap"),
                        (args.dedup_per_query, "dedup_earliest")):
        try:
            frame = pd.read_csv(resolve(path), dtype={"query_id": str})
        except FileNotFoundError:
            continue
        frame["method"] = label
        frames.append(frame)
    per_query = pd.concat(frames, ignore_index=True)
    qrels = pd.read_csv(resolve(args.qrels), dtype={"query_id": str})
    stories = qrels.groupby("query_id")["iteration"].nunique()
    core_ids = set(stories[stories >= args.core_min_stories].index)
    systems = sorted(per_query["system"].unique())

    comparisons: list[tuple[str, str, str, str]] = []  # system, method_a, method_b, label
    for system in systems:
        for method in ("story_cap", "combo", "outlet_cap_m2"):
            comparisons.append((system, method, "none", f"{method} vs none"))
        for method in ("oracle_story_cap", "dedup_earliest"):
            comparisons.append((system, method, "story_cap", f"{method} vs story_cap"))
    # system comparisons against BM25
    for system in ("dense", "crossencoder", "hybrid"):
        if system in systems and "bm25" in systems:
            comparisons.append((f"{system}|bm25", "none", "none", f"{system} vs bm25"))

    rows = []
    for metric in ALL_METRICS:
        subset_ids = core_ids if metric in COVERAGE_METRICS else None
        pivot = _pivot(per_query, metric, subset_ids)
        family = []
        for system, method_a, method_b, label in comparisons:
            if "|" in system:  # cross-system comparison
                sys_a, sys_b = system.split("|")
                key_a, key_b = (sys_a, "none"), (sys_b, "none")
                name = f"{sys_a}_vs_{sys_b}"
            else:
                key_a, key_b = (system, method_a), (system, method_b)
                name = f"{system}_{label.split(' ')[0]}_vs_{method_b}"
            if key_a not in pivot.columns or key_b not in pivot.columns:
                continue
            result = paired_test(
                pivot[key_a].to_numpy(dtype=float),
                pivot[key_b].to_numpy(dtype=float),
            )
            result.update({"metric": metric, "comparison": name,
                           "subset": "core" if subset_ids is not None else "all"})
            family.append(result)
        # pooled method comparisons: average each query's difference over the
        # four systems, so the unit is the query, not the query-system pair
        for method_a, method_b in (("story_cap", "none"), ("combo", "none"),
                                   ("outlet_cap_m2", "none")):
            usable = [s_ for s_ in systems
                      if (s_, method_a) in pivot.columns and (s_, method_b) in pivot.columns]
            if not usable:
                continue
            a_mean = pivot[[(s_, method_a) for s_ in usable]].mean(axis=1)
            b_mean = pivot[[(s_, method_b) for s_ in usable]].mean(axis=1)
            result = paired_test(a_mean.to_numpy(dtype=float), b_mean.to_numpy(dtype=float))
            result.update({"metric": metric,
                           "comparison": f"pooled_{method_a}_vs_{method_b}",
                           "subset": "core" if subset_ids is not None else "all"})
            family.append(result)

        if family:
            adjusted = holm([row["t_p"] if np.isfinite(row["t_p"]) else 1.0 for row in family])
            for row, p_adj in zip(family, adjusted):
                row["holm_p"] = p_adj
            rows.extend(family)

    out = pd.DataFrame(rows)
    out = out[["metric", "subset", "comparison", "n", "mean_diff", "ci_low",
               "ci_high", "t_p", "holm_p", "perm_p"]]
    out = out.sort_values(["metric", "subset", "comparison"])
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
