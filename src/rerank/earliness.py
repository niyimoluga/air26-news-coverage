"""Earliness prior: prefer the earliest report of each online story group.

This is the only time-aware reranker. It may use the publication date of the
**retrieved candidates** (fallback: crawl date); it must never use qrels or the
judged earliest story. Dates come from the candidate frame, which is built by
``apply.py`` from the documents parquet.

For each online story group G (near-duplicate grouping of the candidate texts):

    t_min(G)  = earliest plausible date among the documents in G
    age(d)    = max(0, days(t_min(G) - date(d)))
    earliness(d) = 1 / (1 + age(d))

so the earliest copy of a story scores 1 and later copies decay towards 0. The
final score is a z-normalised retrieval score plus ``lam * earliness(d)``. The
weight ``lam`` is tuned on the pilot qrels only; the grid and the selection rule
are fixed in ``tune.py`` before any evaluation number is looked at.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .story_cap import DEFAULTS as STORY_DEFAULTS
from .story_cap import online_story_groups

LAMBDA_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)
MAX_ALPHA_DROP = 0.05  # team-set guard for the selection rule (see tune.py)


def _z(scores: pd.Series) -> pd.Series:
    std = scores.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=scores.index)
    return (scores - scores.mean()) / std


def earliness_scores(
    candidates: pd.DataFrame,
    *,
    text_col: str = "text",
    date_col: str = "date",
    threshold: float = STORY_DEFAULTS["threshold"],
    shingle_size: int = STORY_DEFAULTS["shingle_size"],
    max_chars: int = STORY_DEFAULTS["max_chars"],
) -> pd.Series:
    """1/(1+age in days) per candidate, relative to its online story group."""
    frame = candidates.reset_index(drop=True)
    groups = online_story_groups(
        frame[text_col].tolist(),
        threshold=threshold,
        shingle_size=shingle_size,
        max_chars=max_chars,
    )
    dates = pd.to_datetime(frame[date_col], utc=True, errors="coerce")
    group_min = dates.groupby(pd.Series(groups, index=frame.index)).transform("min")
    age_days = (group_min - dates).dt.total_seconds() / 86400.0
    age_days = age_days.clip(lower=0).fillna(0.0)
    return 1.0 / (1.0 + age_days)


def apply_earliness(
    candidates: pd.DataFrame,
    *,
    lam: float,
    k: int | None = None,
    score_col: str = "score",
    text_col: str = "text",
    date_col: str = "date",
    threshold: float = STORY_DEFAULTS["threshold"],
) -> pd.DataFrame:
    """Re-rank by ``z(score) + lam * earliness``."""
    frame = candidates.reset_index(drop=True)
    early = earliness_scores(
        frame, text_col=text_col, date_col=date_col, threshold=threshold
    )
    frame = frame.assign(
        _earliness=early.to_numpy(),
        _combined=_z(frame[score_col]) + lam * early.to_numpy(),
    )
    frame = frame.sort_values("_combined", ascending=False, kind="stable")
    if k is not None:
        frame = frame.head(k)
    frame = frame.assign(score=frame["_combined"])
    return frame.drop(columns=["_earliness", "_combined"]).reset_index(drop=True)
