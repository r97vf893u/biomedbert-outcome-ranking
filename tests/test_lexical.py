import numpy as np
import pandas as pd
import pytest

from src.lexical import lexical_scores

RARITY = np.log(1.2)


@pytest.mark.parametrize("query, expected", [
    ("Pain", [RARITY * 2.5 / 2.125, RARITY * 5.0 / 3.875]),
    ("pain pain", [RARITY * 2.5 / 2.125, RARITY * 5.0 / 3.875]),
    ("fell", [np.log(2.0) * 2.5 / 2.125, 0.0]),
    ("survival", [0.0, 0.0]),
])
def test_scores_match_hand_values(query, expected):
    pairs = pd.DataFrame({"query_id": "NCT1-0", "sentence_id": ["a", "b"],
                          "outcome_text": query, "text": ["pain fell", "pain pain rose again"]})
    assert lexical_scores(pairs) == pytest.approx(expected)


def test_shared_sentences_keep_their_query():
    pairs = pd.DataFrame({"query_id": ["q1", "q2", "q2", "q1"],
                          "sentence_id": ["a", "a", "b", "b"],
                          "outcome_text": ["pain", "death", "death", "pain"],
                          "text": ["pain fell", "pain fell", "death rose", "death rose"]})
    assert (lexical_scores(pairs) > 0).tolist() == [True, False, True, False]
