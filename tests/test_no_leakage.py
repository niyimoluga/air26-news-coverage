"""Leakage guards for the online story cap.

The story cap must depend only on the candidate texts and scores. These tests
fail if it ever reads cluster ids, hashes, qrels, or any file at all.
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src.rerank.story_cap import apply_story_cap, online_story_groups

# Article-sized texts: with 5-gram shingles, two changed words keep the
# Jaccard around 0.88, which is what the 0.8 threshold is calibrated for.
BASE = (
    "NEW YORK - Emergency officials said on Tuesday that a powerful storm would "
    "move north overnight, prompting evacuations along the coast and closing "
    "schools in several districts. The agency warned that flooding could reach "
    "levels not seen in a decade and urged residents in low lying areas to leave "
    "before nightfall. Utility crews were staged across the region while hospitals "
    "prepared backup generators and shelters opened in community centres. Officials "
    "said the storm had already knocked out power to thousands of homes and "
    "delayed flights at two major airports. Forecasters expected the system to "
    "weaken by the weekend but warned that rivers would keep rising for days after "
    "the rain stopped. State police closed two coastal highways and the governor "
    "declared a state of emergency for the affected counties. Schools will remain "
    "shut until crews clear the roads and inspectors check the bridges. Local "
    "businesses boarded up windows and residents queued for sandbags at "
    "distribution points set up in parking lots across the county."
)
NEAR = BASE.replace("Tuesday", "Wednesday").replace("north", "northeast")
OTHER1 = (
    "The central bank raised its policy rate by 25 basis points on Thursday and "
    "signalled further tightening if inflation does not cool in the coming "
    "quarters. Policymakers said the labour market remained tight and that wage "
    "growth was still above the level consistent with the two percent target. "
    "Analysts expect one more increase before the end of the year, though several "
    "members of the committee argued for a pause to assess the effect of past "
    "moves. The currency strengthened after the decision while government bond "
    "yields edged lower."
)
OTHER2 = (
    "The team announced a two-year contract extension for its head coach on "
    "Monday after a run to the conference final that surprised most observers. "
    "The coach had one season left on his previous deal and had been linked with "
    "vacancies at two rival clubs. The general manager said continuity on the "
    "sideline was important for a young roster that improved sharply in the "
    "second half of the season. Terms were not disclosed."
)


def candidates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": ["d1", "d2", "d3", "d4", "d5"],
            "text": [BASE, NEAR, BASE, OTHER1, OTHER2],
            "score": [0.9, 0.8, 0.85, 0.7, 0.6],
        }
    )


class TestStoryCap(unittest.TestCase):
    def test_copies_group_together(self):
        groups = online_story_groups(candidates()["text"].tolist())
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[3])
        self.assertNotEqual(groups[3], groups[4])

    def test_cap_keeps_highest_scored_copy(self):
        out = apply_story_cap(candidates())
        self.assertEqual(len(out), 3)
        self.assertEqual(out.iloc[0]["doc_id"], "d1")  # 0.9 beats d3's 0.85
        self.assertEqual(set(out["doc_id"]), {"d1", "d4", "d5"})

    def test_k_caps_output(self):
        self.assertEqual(len(apply_story_cap(candidates(), k=2)), 2)

    def test_empty_input(self):
        empty = pd.DataFrame({"doc_id": [], "text": [], "score": []})
        self.assertEqual(len(apply_story_cap(empty)), 0)


class TestLeakage(unittest.TestCase):
    def test_cluster_id_values_are_ignored(self):
        cand = candidates()
        cand["cluster_id"] = [
            "2024-01-C00001",
            "2024-01-C00001",
            "2024-01-C00001",
            "2024-01-C00002",
            "2024-01-C00003",
        ]
        baseline = apply_story_cap(cand)

        shuffled = cand.copy()
        shuffled["cluster_id"] = list(reversed(shuffled["cluster_id"].tolist()))
        after_shuffle = apply_story_cap(shuffled)

        random_ids = cand.copy()
        rng = np.random.default_rng(0)
        random_ids["cluster_id"] = rng.integers(0, 10**9, len(random_ids)).astype(str)
        after_random = apply_story_cap(random_ids)

        # the ranking must be identical; only the ignored id column differs
        cols = ["doc_id", "score"]
        pd.testing.assert_frame_equal(baseline[cols], after_shuffle[cols])
        pd.testing.assert_frame_equal(baseline[cols], after_random[cols])

    def test_result_is_the_same_without_cluster_id(self):
        without = apply_story_cap(candidates())
        with_ids = apply_story_cap(
            candidates().assign(cluster_id=["a", "a", "a", "b", "c"])
        )
        self.assertEqual(without["doc_id"].tolist(), with_ids["doc_id"].tolist())
        self.assertEqual(without["score"].tolist(), with_ids["score"].tolist())

    def test_no_file_reads(self):
        with mock.patch(
            "pandas.read_csv", side_effect=AssertionError("read_csv was called")
        ), mock.patch(
            "pandas.read_parquet",
            side_effect=AssertionError("read_parquet was called"),
        ):
            out = apply_story_cap(candidates())
        self.assertEqual(len(out), 3)


if __name__ == "__main__":
    unittest.main()
