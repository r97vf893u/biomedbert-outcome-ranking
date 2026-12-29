import pandas as pd
import pytest

from src.config import SplitSettings
from src.splits import trial_splits

SETTINGS = SplitSettings(train_share=0.6, validation_share=0.2, seed=5, min_stratum=10)


def trial_frame(rare=0):
    areas = [area for area in ("heart failure", "breast cancer", "asthma") for _ in range(40)]
    areas += [f"rare {index}" for index in range(rare)]
    return pd.DataFrame([{"nct_id": f"NCT{index:03d}", "outcome_index": outcome, "area": area}
                         for index, area in enumerate(areas) for outcome in range(3)])


def test_each_trial_has_one_split():
    trials = trial_frame()
    splits = trial_splits(trials, SETTINGS)
    assert splits["nct_id"].tolist() == sorted(trials["nct_id"].unique())


def test_shares_hold_within_every_stratum():
    splits = trial_splits(trial_frame(), SETTINGS)
    counts = splits.groupby(["stratum", "split"]).size().unstack()
    assert counts.to_dict("list") == {"test": [8] * 3, "train": [24] * 3, "validation": [8] * 3}


@pytest.mark.parametrize("rare, stratum", [(6, "other"), (3, "asthma")])
def test_rare_areas_are_pooled(rare, stratum):
    trials = trial_frame(rare)
    if stratum != "other":
        extra = pd.DataFrame([{"nct_id": "NCT900", "outcome_index": 0, "area": stratum}])
        trials = pd.concat([trials, extra])
    splits = trial_splits(trials, SETTINGS).set_index("nct_id")
    assert splits.loc[[f"NCT{120 + index}" for index in range(rare)], "stratum"].eq(stratum).all()
