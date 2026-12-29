"""Paired bootstrap over trials and an exact McNemar test, both read from per item records."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from evaluation.metrics import metric_names
from src.config import BASELINES, EVAL, PATHS, EvalSettings, directories


def paired_records(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Records of two systems joined on the query, which both must have scored."""
    columns = ["query_id", "trial_id", *metric_names(first)]
    joined = first[columns].merge(second[columns], on=["query_id", "trial_id"],
                                  suffixes=("_first", "_second"), validate="1:1")
    if not len(joined) == len(first) == len(second):
        raise ValueError(f"systems scored different queries, {len(first)} and {len(second)} "
                         f"with {len(joined)} in common")
    return joined


def holm_adjusted(values: np.ndarray) -> np.ndarray:
    """Holm step down adjustment over the metrics reported in one table."""
    order = np.argsort(values)
    scaled = values[order] * (values.size - np.arange(values.size))
    adjusted = np.empty(values.size)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def bootstrap_table(joined: pd.DataFrame, names: tuple,
                    settings: EvalSettings = EVAL) -> pd.DataFrame:
    """Percentile interval and null centered p value of every metric, resampling whole trials."""
    metrics = [name.removesuffix("_first") for name in joined if name.endswith("_first")]
    left, right = (joined[[f"{metric}_{side}" for metric in metrics]].to_numpy(dtype=np.float64)
                   for side in ("first", "second"))
    trials = pd.DataFrame(left - right).groupby(joined["trial_id"].to_numpy())
    totals, sizes = trials.sum().to_numpy(), trials.size().to_numpy()
    counts = np.random.default_rng(settings.seed).multinomial(
        sizes.size, np.full(sizes.size, 1.0 / sizes.size), size=settings.resamples)
    draws = (counts @ totals) / (counts @ sizes)[:, None]
    delta = (left - right).mean(axis=0)
    low, high = np.quantile(draws, [settings.alpha / 2, 1.0 - settings.alpha / 2], axis=0)
    extreme = (np.abs(draws - delta) >= np.abs(delta)).sum(axis=0)
    p_value = (1.0 + extreme) / (1.0 + settings.resamples)
    return pd.DataFrame({"metric": metrics, f"mean_{names[0]}": left.mean(axis=0),
                         f"mean_{names[1]}": right.mean(axis=0), "delta": delta, "low": low,
                         "high": high, "p_value": p_value, "p_holm": holm_adjusted(p_value)})


def mcnemar_table(joined: pd.DataFrame, names: tuple,
                  settings: EvalSettings = EVAL) -> pd.DataFrame:
    """Exact test on binary success over the first outcome of each trial, which are independent."""
    single = joined.sort_values("query_id").drop_duplicates("trial_id")
    rows = []
    for k in settings.k_values:
        left, right = (single[f"success_at_{k}_{side}"] == 1 for side in ("first", "second"))
        wins, losses = int((left & ~right).sum()), int((right & ~left).sum())
        p_value = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        rows.append((f"success_at_{k}", len(single), wins, losses, p_value))
    table = pd.DataFrame(rows, columns=["metric", "trials", f"only_{names[0]}",
                                        f"only_{names[1]}", "p_value"])
    return table.assign(p_holm=holm_adjusted(table["p_value"].to_numpy()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    split = parser.parse_args().split
    directories()
    model = pd.read_parquet(PATHS.metrics / f"items_model_{split}.parquet")
    for baseline in BASELINES:
        joined = paired_records(
            model, pd.read_parquet(PATHS.metrics / f"items_{baseline}_{split}.parquet"))
        for label, test in (("bootstrap", bootstrap_table), ("mcnemar", mcnemar_table)):
            table = test(joined, ("model", baseline))
            table.to_csv(PATHS.metrics / f"{label}_{baseline}_{split}.csv", index=False)
            print(f"{label} model against {baseline} metrics {len(table)} "
                  f"largest adjusted p {table['p_holm'].max():.2g}")
