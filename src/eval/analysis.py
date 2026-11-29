"""P9 analysis: RQ3 splits, error analysis and the figures.

Reads the per-query metric tables and writes:

    results/metrics/analysis_by_style.csv       entity vs descriptive
    results/metrics/analysis_by_event_size.csv  number of relevant stories
    results/metrics/analysis_tradeoff.csv       per-query d nDCG vs d a-nDCG
    results/metrics/analysis_errors.csv         3 successes + 3 failures
    results/figures/*.png                       the figures for the write-up
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..data.common import resolve  # noqa: E402

MAIN_METHODS = ("none", "story_cap", "outlet_cap_m1", "outlet_cap_m2",
                "outlet_cap_m3", "earliness", "combo")
COLORS = {"none": "#4c72b0", "story_cap": "#dd8452", "combo": "#55a868",
          "outlet_cap_m2": "#8172b3"}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[figure] {path}")


def load_inputs(args):
    per_query = pd.read_csv(resolve(args.per_query), dtype={"query_id": str})
    queries = pd.read_csv(resolve(args.queries), dtype=str, keep_default_na=False)
    qrels = pd.read_csv(resolve(args.qrels), dtype={"query_id": str})
    story_map = pd.read_csv(resolve(args.story_map),
                            dtype={"qid": str, "cluster_id": str, "story_id": str})
    runs = {}
    for system in per_query["system"].unique():
        path = resolve(args.runs_dir) / f"{system}__none.parquet"
        if path.exists():
            runs[system] = pd.read_parquet(path)
    return per_query, queries, qrels, story_map, runs


def event_size_table(per_query: pd.DataFrame, qrels: pd.DataFrame) -> pd.DataFrame:
    stories = qrels.groupby("query_id")["iteration"].nunique().rename("n_stories")
    frame = per_query.merge(stories, on="query_id", how="left")
    bins = [0, 2, 5, 10, 1000]
    labels = ["2", "3-5", "6-10", ">10"]
    frame["event_size"] = pd.cut(frame["n_stories"], bins=bins, labels=labels)
    metrics = ["nDCG@10", "a-nDCG@10", "StRecall@10", "Redundancy@10", "Earliest@10"]
    return (
        frame.groupby(["method", "event_size"], observed=True)[metrics]
        .mean()
        .reset_index()
    )


def style_table(per_query: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    style = queries.set_index("qid")["style"].to_dict()
    frame = per_query.assign(style=per_query["query_id"].map(style))
    metrics = ["nDCG@10", "a-nDCG@10", "StRecall@10", "Redundancy@10", "Earliest@10"]
    return (
        frame.groupby(["system", "method", "style"], observed=True)[metrics]
        .mean()
        .reset_index()
    )


def tradeoff_table(per_query: pd.DataFrame, qrels: pd.DataFrame) -> pd.DataFrame:
    stories = qrels.groupby("query_id")["iteration"].nunique().rename("n_stories")
    base = per_query[per_query["method"] == "none"].set_index(["query_id", "system"])
    rows = []
    for method in ("story_cap", "combo"):
        subset = per_query[per_query["method"] == method]
        columns = ["query_id", "system", "nDCG@10", "a-nDCG@10", "StRecall@10"]
        for qid, system, ndcg, andcg, strecall in subset[columns].itertuples(
            index=False, name=None
        ):
            if (qid, system) not in base.index:
                continue
            b = base.loc[(qid, system)]
            rows.append(
                {
                    "system": system,
                    "method": method,
                    "query_id": qid,
                    "n_stories": int(stories.get(qid, 0)),
                    "d_nDCG": ndcg - b["nDCG@10"],
                    "d_a_nDCG": andcg - b["a-nDCG@10"],
                    "d_StRecall": strecall - b["StRecall@10"],
                }
            )
    return pd.DataFrame(rows)


def error_analysis(per_query: pd.DataFrame, tradeoff: pd.DataFrame) -> pd.DataFrame:
    story = tradeoff[tradeoff["method"] == "story_cap"].copy()
    successes = story.sort_values("d_a_nDCG", ascending=False).head(3)
    failures = story.sort_values("d_nDCG").head(3)
    successes = successes.assign(kind="success")
    failures = failures.assign(kind="failure")
    return pd.concat([successes, failures], ignore_index=True)


def figure_main(per_query: pd.DataFrame, out: Path) -> None:
    methods = ["none", "outlet_cap_m2", "story_cap", "combo"]
    metrics = ["nDCG@10", "a-nDCG@10", "StRecall@10"]
    systems = sorted(per_query["system"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(systems))
    width = 0.2
    for ax, metric in zip(axes, metrics):
        for i, method in enumerate(methods):
            values = [
                per_query[(per_query["system"] == s) & (per_query["method"] == method)][metric].mean()
                for s in systems
            ]
            ax.bar(x + (i - 1.5) * width, values, width, label=method,
                   color=COLORS.get(method, "#999999"))
        ax.set_xticks(x)
        ax.set_xticklabels(systems, rotation=20, ha="right")
        ax.set_title(metric)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("mean over 50 queries")
    axes[-1].legend(fontsize=8)
    _save(fig, out / "fig_main.png")


def figure_tradeoff(tradeoff: pd.DataFrame, out: Path) -> None:
    frame = tradeoff[tradeoff["method"] == "story_cap"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    scatter = ax.scatter(frame["d_nDCG"], frame["d_a_nDCG"], c=frame["n_stories"],
                         cmap="viridis", s=28, alpha=0.8)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Δ nDCG@10 (story cap − base)")
    ax.set_ylabel("Δ α-nDCG@10 (story cap − base)")
    ax.set_title("Per-query trade-off, story cap (50 queries × 4 systems)")
    fig.colorbar(scatter, ax=ax, label="relevant stories")
    ax.grid(alpha=0.3)
    _save(fig, out / "fig_tradeoff.png")


def figure_event_size(table: pd.DataFrame, out: Path) -> None:
    frame = table[table["method"] == "story_cap"]
    base = table[table["method"] == "none"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric in zip(axes, ["a-nDCG@10", "StRecall@10"]):
        ax.plot(base["event_size"].astype(str), base[metric], "o--",
                label="base", color=COLORS["none"])
        ax.plot(frame["event_size"].astype(str), frame[metric], "s-",
                label="story cap", color=COLORS["story_cap"])
        ax.set_xlabel("relevant stories per query")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    _save(fig, out / "fig_event_size.png")


def figure_style(table: pd.DataFrame, out: Path) -> None:
    frame = table[table["method"].isin(["none", "story_cap"])]
    systems = sorted(frame["system"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric in zip(axes, ["a-nDCG@10", "nDCG@10"]):
        x = np.arange(len(systems))
        for i, (style, marker) in enumerate([("entity", "o"), ("descriptive", "s")]):
            for method, color in [("none", COLORS["none"]), ("story_cap", COLORS["story_cap"])]:
                values = []
                for s in systems:
                    row = frame[(frame["system"] == s) & (frame["method"] == method)
                                & (frame["style"] == style)]
                    values.append(row[metric].mean() if len(row) else np.nan)
                ax.plot(x, values, marker=marker, color=color,
                        linestyle="-" if method == "story_cap" else "--",
                        label=f"{style} / {method}")
        ax.set_xticks(x)
        ax.set_xticklabels(systems, rotation=20, ha="right")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    _save(fig, out / "fig_style.png")


def figure_oracle(per_query: pd.DataFrame, oracle: pd.DataFrame, out: Path) -> None:
    systems = sorted(per_query["system"].unique())
    online = per_query[per_query["method"] == "story_cap"].groupby("system")["StRecall@10"].mean()
    oracle_mean = oracle.groupby("system")["StRecall@10"].mean()
    base = per_query[per_query["method"] == "none"].groupby("system")["StRecall@10"].mean()
    x = np.arange(len(systems))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(x - 0.25, [base.get(s, np.nan) for s in systems], 0.25, label="base")
    ax.bar(x, [online.get(s, np.nan) for s in systems], 0.25, label="online story cap")
    ax.bar(x + 0.25, [oracle_mean.get(s, np.nan) for s in systems], 0.25, label="oracle story cap")
    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=20, ha="right")
    ax.set_ylabel("StRecall@10")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out / "fig_oracle.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-query", default="results/metrics/reranked_metrics_per_query.csv")
    parser.add_argument("--oracle-per-query", default="results/metrics/oracle_metrics_per_query.csv")
    parser.add_argument("--queries", default="queries/queries.csv")
    parser.add_argument("--qrels", default="results/qrels/qrels_doc.csv")
    parser.add_argument("--story-map", default="results/qrels/story_map.csv")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args()

    metrics_dir = resolve(args.metrics_dir)
    figures_dir = resolve(args.figures_dir)
    per_query, queries, qrels, story_map, runs = load_inputs(args)

    by_event = event_size_table(per_query, qrels)
    by_style = style_table(per_query, queries)
    tradeoff = tradeoff_table(per_query, qrels)
    errors = error_analysis(per_query, tradeoff)

    by_event.to_csv(metrics_dir / "analysis_by_event_size.csv", index=False)
    by_style.to_csv(metrics_dir / "analysis_by_style.csv", index=False)
    tradeoff.to_csv(metrics_dir / "analysis_tradeoff.csv", index=False)
    errors.to_csv(metrics_dir / "analysis_errors.csv", index=False)

    print("=== effect by event size (story cap, mean over systems) ===")
    print(
        by_event[by_event["method"].isin(["none", "story_cap"])]
        .groupby(["method", "event_size"], observed=True)[["nDCG@10", "a-nDCG@10", "StRecall@10"]]
        .mean()
        .round(3)
        .to_string()
    )
    print("\n=== effect by query style (mean over systems) ===")
    print(
        by_style[by_style["method"].isin(["none", "story_cap"])]
        .groupby(["method", "style"], observed=True)[["nDCG@10", "a-nDCG@10", "StRecall@10"]]
        .mean()
        .round(3)
        .to_string()
    )
    print("\n=== error analysis ===")
    print(errors[["kind", "system", "query_id", "n_stories", "d_nDCG", "d_a_nDCG", "d_StRecall"]]
          .round(3).to_string(index=False))

    figure_main(per_query, figures_dir)
    figure_tradeoff(tradeoff, figures_dir)
    figure_event_size(by_event, figures_dir)
    figure_style(by_style, figures_dir)
    try:
        oracle = pd.read_csv(resolve(args.oracle_per_query), dtype={"query_id": str})
        figure_oracle(per_query, oracle, figures_dir)
    except FileNotFoundError:
        print("[warn] oracle per-query table missing; skipping fig_oracle")


if __name__ == "__main__":
    main()
