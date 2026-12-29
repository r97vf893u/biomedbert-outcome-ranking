import numpy as np
import pandas as pd
import pytest

from ablations import studies
from src.config import MODEL, PAIRS, Paths, directories

TEXTS = pd.DataFrame({"query_id": np.repeat(["A-0", "B-0", "C-0"], 2),
                      "sentence_id": ["a", "b"] * 3, "label": [1, 0] * 3,
                      "split": np.repeat(["train", "validation", "test"], 2)})


def runs(first, second):
    return pd.DataFrame({"query_id": ["A-0", "B-0"] * 2, "trial_id": ["A", "B"] * 2,
                         "reciprocal_rank": [*first, *second], "seed": [13, 13, 17, 17]})


def test_study_averages_over_seeds():
    row = studies.study_table(runs([1.0, 0.5], [0.5, 0.5]), runs([0.5, 0.5], [0.5, 0.5]),
                              ("reference", "variant")).iloc[0]
    assert row["delta"] == pytest.approx(0.125)
    assert row[["seed_range_reference", "seed_range_variant"]].tolist() == [0.25, 0.0]


@pytest.mark.parametrize("name, encoder, share, described", [
    ("encoder_choice", "bert-base-uncased", PAIRS.hard_share, True),
    ("negative_sampling", MODEL.name, 0.0, True),
    ("input_scope", MODEL.name, PAIRS.hard_share, False)])
def test_variants_are_scored_on_standard_pools(monkeypatch, tmp_path, name, encoder, share,
                                               described):
    fitted, scored = [], []

    def texts(settings, _):
        return TEXTS.assign(share=settings.hard_share, described=settings.include_description)

    def pools(frame):
        return tuple(frame[["split", "share", "described"]].iloc[0])

    def fit(training, validation, destination, model):
        fitted.append((pools(training), pools(validation), model.name, model.seed))
        return destination

    def scores(frame, *_):
        scored.append(pools(frame))
        return np.zeros(len(frame))

    for target, stub in (("variant_texts", texts), ("fine_tune", fit), ("model_scores", scores)):
        monkeypatch.setattr(studies, target, stub)
    directories(Paths(tmp_path))
    records = studies.variant_records(name, studies.STUDIES[name], paths=Paths(tmp_path))
    held = ("validation", PAIRS.hard_share, described)
    assert fitted == [(("train", share, described), held, encoder, seed) for seed in (13, 17, 23)]
    assert scored == [("test", PAIRS.hard_share, described)] * 3
    assert records["seed"].tolist() == [13, 17, 23]
