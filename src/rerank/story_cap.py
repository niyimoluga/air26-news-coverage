"""Online story cap: keep one result per near-duplicate story.

This is the leakage-critical reranker. It groups the candidates the retriever
returned using **their text only** and keeps the highest-scored member of each
group. It must never read ``cluster_id``, ``text_xxhash64``, qrels or dates:
the grouping is exactly what a real news aggregator could compute from its own
result list.

Grouping uses the exact Jaccard of 5-gram shingle sets. MinHash+LSH is not used
here on purpose: the candidate list is short (<= a few hundred), so all pairs
are affordable, and datasketch's LSH banding at threshold 0.8 (b=9, r=13 for
num_perm=128) has ~40 % false negatives at exactly that similarity, which would
silently miss copies. The functions take a candidate frame with ``doc_id``,
``text`` and ``score``; a ``cluster_id`` column, if present, is ignored.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from ..data.common import word_shingles

DEFAULTS = dict(threshold=0.8, shingle_size=5, max_chars=800)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def online_story_groups(
    texts: Sequence[str],
    *,
    threshold: float = DEFAULTS["threshold"],
    shingle_size: int = DEFAULTS["shingle_size"],
    max_chars: int = DEFAULTS["max_chars"],
) -> list[int]:
    """Group candidate texts by near-duplicate content.

    Returns one group id per input text. Empty texts each get their own group.
    Exact Jaccard on word ``shingle_size``-grams, so the result is deterministic
    and does not depend on LSH parameters.
    """
    n = len(texts)
    if n == 0:
        return []

    shingles: list[set[str]] = [
        set(word_shingles(str(text)[:max_chars], k=shingle_size)) for text in texts
    ]

    uf = _UnionFind(n)
    for i in range(n):
        a = shingles[i]
        if not a:
            continue
        for j in range(i + 1, n):
            b = shingles[j]
            if not b:
                continue
            union = len(a | b)
            if union and len(a & b) / union >= threshold:
                uf.union(i, j)

    roots: dict[int, int] = {}
    groups: list[int] = []
    for i in range(n):
        root = uf.find(i)
        if root not in roots:
            roots[root] = len(roots)
        groups.append(roots[root])
    return groups


def apply_story_cap(
    candidates: pd.DataFrame,
    *,
    k: int | None = None,
    score_col: str = "score",
    text_col: str = "text",
    threshold: float = DEFAULTS["threshold"],
    shingle_size: int = DEFAULTS["shingle_size"],
    max_chars: int = DEFAULTS["max_chars"],
) -> pd.DataFrame:
    """Greedy story cap: keep the best candidate of each online group.

    Candidates are sorted by score; the first member of each story group is
    kept, later copies are dropped. ``k`` caps the output length.
    """
    frame = candidates.reset_index(drop=True)
    groups = online_story_groups(
        frame[text_col].tolist(),
        threshold=threshold,
        shingle_size=shingle_size,
        max_chars=max_chars,
    )
    frame = frame.assign(_story_group=groups)
    frame = frame.sort_values(score_col, ascending=False, kind="stable")
    kept = frame.groupby("_story_group", sort=False).head(1)
    if k is not None:
        kept = kept.head(k)
    return kept.drop(columns=["_story_group"]).reset_index(drop=True)
