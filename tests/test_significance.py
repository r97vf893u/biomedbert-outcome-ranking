import numpy as np
import pandas as pd
import pytest

from evaluation.significance import bootstrap_table, holm_adjusted, mcnemar_table, paired_records
from src.config import EvalSettings

SETTINGS = EvalSettings(k_values=(1,), resamples=300)
NAMES = ("model", "lexical")


def records(trials, successes, ranks=None):
    order = pd.Series(trials).groupby(trials).cumcount().astype(str)
    return pd.DataFrame({"query_id": pd.Series(trials) + "-" + order, "trial_id": trials,
                         "reciprocal_rank": successes if ranks is None else ranks,
                         "success_at_1": successes})


def test_bootstrap_matches_explicit_resampling():
    rng = np.random.default_rng(0)
    trials = np.repeat(["A", "B", "C", "D", "E"], [1, 4, 2, 3, 1])
    first, second = (records(trials, rng.integers(0, 2, 11), rng.random(11)) for _ in range(2))
    table = bootstrap_table(paired_records(first, second), NAMES, SETTINGS).set_index("metric")
    difference = (first["reciprocal_rank"] - second["reciprocal_rank"]).to_numpy()
    counts = np.random.default_rng(SETTINGS.seed).multinomial(5, np.full(5, 0.2), size=300)
    draws = np.array([np.concatenate([np.tile(difference[trials == trial], times)
                                      for trial, times in zip("ABCDE", row)]).mean()
                      for row in counts])
    observed = difference.mean()
    row = table.loc["reciprocal_rank"]
    assert row["delta"] == pytest.approx(observed)
    assert row["delta"] == pytest.approx(row["mean_model"] - row["mean_lexical"])
    assert [row["low"], row["high"]] == pytest.approx(np.quantile(draws, [0.025, 0.975]))
    extreme = (np.abs(draws - observed) >= abs(observed)).sum()
    assert row["p_value"] == pytest.approx((1 + extreme) / 301)


@pytest.mark.parametrize("second, p_value", [([1, 1, 1], 1.0), ([0, 0, 0], 1 / 301)])
def test_bootstrap_extremes(second, p_value):
    joined = paired_records(records(["A", "B", "C"], [1, 1, 1]), records(["A", "B", "C"], second))
    assert bootstrap_table(joined, NAMES, SETTINGS)["p_value"].tolist() == [p_value] * 2


@pytest.mark.parametrize("trials", [["A", "B"], ["A", "B", "D"]])
def test_different_queries_are_an_error(trials):
    with pytest.raises(ValueError, match="different queries"):
        paired_records(records(["A", "B", "C"], [1, 0, 1]), records(trials, [1] * len(trials)))


@pytest.mark.parametrize("first, second, wins, losses, p_value", [
    ([1, 1, 1, 0, 1], [0, 0, 0, 1, 1], 3, 1, 0.625),
    ([1, 0, 1, 0, 1], [1, 0, 1, 0, 1], 0, 0, 1.0),
])
def test_mcnemar_counts_each_trial_once(first, second, wins, losses, p_value):
    trials = np.repeat(["A", "B", "C", "D", "E"], 2)
    flipped = [value for success in first for value in (success, 1)]
    joined = paired_records(records(trials, flipped),
                            records(trials, [value for success in second
                                             for value in (success, 0)]))
    row = mcnemar_table(joined, NAMES, SETTINGS).iloc[0]
    assert row[["trials", "only_model", "only_lexical"]].tolist() == [5, wins, losses]
    assert row["p_value"] == pytest.approx(p_value)


@pytest.mark.parametrize("raw, expected", [
    ([0.01, 0.04, 0.03, 0.005], [0.03, 0.06, 0.06, 0.02]), ([0.5, 0.6], [1.0, 1.0])])
def test_holm_adjustment(raw, expected):
    assert holm_adjusted(np.array(raw)) == pytest.approx(expected)
