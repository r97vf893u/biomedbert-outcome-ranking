import numpy as np
import pandas as pd
import pytest

from src.ranking import ranking_table


def pair_frame(queries):
    return pd.DataFrame({"query_id": np.repeat([f"NCT{i:03d}-0" for i in range(queries)], 2),
                         "sentence_id": ["a", "z"] * queries, "label": [0, 1] * queries})


def test_higher_scores_rank_first():
    ranking = ranking_table(pair_frame(2), np.array([0.1, 0.9, 0.8, -2.0]))
    assert ranking["sentence_id"].tolist() == ["z", "a", "a", "z"]
    assert ranking["rank"].tolist() == [1, 2, 1, 2]


def test_ties_do_not_follow_the_identifier():
    ranking = ranking_table(pair_frame(400), np.zeros(800))
    assert 0.4 < ranking.loc[ranking["rank"] == 1, "label"].mean() < 0.6


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_scores_must_be_finite(value):
    with pytest.raises(ValueError, match="finite"):
        ranking_table(pair_frame(1), np.array([value, 0.0]))
