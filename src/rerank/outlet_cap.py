"""Outlet cap: at most ``m`` results per hostname.

A simple, deployable diversification baseline (a news aggregator can compute
the hostname from its own result list). It complements the story cap: ten
outlets can carry one identical text, so the story cap removes more redundancy,
while the outlet cap limits how much one publisher can flood the list.

The default ``m`` is fixed in advance (see the README): m = 2 for the headline
setting, m = 1 and m = 3 reported as an ablation.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_M = 2
ABLATION_M = (1, 3)


def apply_outlet_cap(
    candidates: pd.DataFrame,
    *,
    m: int = DEFAULT_M,
    k: int | None = None,
    score_col: str = "score",
    host_col: str = "host",
) -> pd.DataFrame:
    """Greedy: walk the ranking by score and keep at most ``m`` rows per host."""
    if m < 1:
        raise ValueError("m must be >= 1")
    frame = candidates.reset_index(drop=True)
    frame = frame.sort_values(score_col, ascending=False, kind="stable")
    kept = frame.groupby(host_col, sort=False).head(m)
    kept = kept.sort_values(score_col, ascending=False, kind="stable")
    if k is not None:
        kept = kept.head(k)
    return kept.reset_index(drop=True)
