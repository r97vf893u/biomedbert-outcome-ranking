import pandas as pd
import pytest

from evaluation.metrics import item_records, summary_table
from src.config import EvalSettings

SETTINGS = EvalSettings(k_values=(1, 3, 50))
RANKING = pd.DataFrame({
    "query_id": ["NCT1-0"] * 4 + ["NCT1-1"] * 4 + ["NCT2-0"] * 2,
    "label": [1, 0, 1, 1, 0, 0, 1, 0, 0, 0],
    "rank": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2],
})


@pytest.mark.parametrize("metric, expected", [
    ("reciprocal_rank", [1.0, 1 / 3, 0.0]),
    ("success_at_1", [1, 0, 0]),
    ("success_at_3", [1, 1, 0]),
    ("recall_at_1", [1 / 3, 0.0, 0.0]),
    ("recall_at_3", [2 / 3, 1.0, 0.0]),
    ("recall_at_50", [1.0, 1.0, 0.0]),
    ("positives", [3, 1, 0]),
    ("trial_id", ["NCT1", "NCT1", "NCT2"]),
])
def test_records_match_hand_values(metric, expected):
    values = item_records(RANKING, SETTINGS)[metric].tolist()
    assert values == (expected if metric == "trial_id" else pytest.approx(expected))


def test_row_order_does_not_matter():
    shuffled = RANKING.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(item_records(shuffled, SETTINGS), item_records(RANKING, SETTINGS))


def test_summary_averages_queries_and_trials():
    summary = summary_table(item_records(RANKING, SETTINGS)).set_index("metric")
    assert summary["value"][["reciprocal_rank", "recall_at_3"]].tolist() == pytest.approx(
        [4 / 9, 5 / 9])
    assert summary["trial_value"][["reciprocal_rank", "recall_at_3"]].tolist() == pytest.approx(
        [1 / 3, 5 / 12])
    assert summary[["queries", "trials"]].drop_duplicates().to_numpy().tolist() == [[3, 2]]


@pytest.mark.parametrize("metric, ceiling", [
    ("reciprocal_rank", 2 / 3), ("success_at_1", 2 / 3), ("recall_at_1", 4 / 9),
    ("recall_at_3", 2 / 3), ("recall_at_50", 2 / 3)])
def test_ceiling_is_what_a_perfect_ranking_scores(metric, ceiling):
    perfect = RANKING.sort_values(["query_id", "label"], ascending=[True, False])
    perfect = perfect.assign(rank=perfect.groupby("query_id").cumcount() + 1)
    summary = summary_table(item_records(perfect, SETTINGS)).set_index("metric")
    assert summary.loc[metric, "ceiling"] == pytest.approx(ceiling)
    assert summary.loc[metric, "value"] == pytest.approx(ceiling)


def test_empty_ranking_is_an_error():
    with pytest.raises(ValueError, match="no candidates"):
        item_records(RANKING.head(0), SETTINGS)
