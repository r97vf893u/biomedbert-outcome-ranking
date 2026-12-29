"""Train, validation, and test partitions keyed on trial and stratified by condition area."""

import math

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PATHS, SPLITS, SplitSettings, directories


def stratum_minimum(settings: SplitSettings) -> int:
    """Smallest stratum that can still reach all three splits under the configured shares."""
    return math.ceil(2.0 / (1.0 - settings.train_share))


def strata(areas: pd.Series, settings: SplitSettings) -> pd.Series:
    """Condition areas with rare levels pooled, which lets every stratum reach all three splits."""
    pooled = areas.where(areas.map(areas.value_counts()) >= settings.min_stratum,
                         settings.other_label)
    counts = pooled.value_counts()
    return pooled.where(pooled.map(counts) >= stratum_minimum(settings), counts.idxmax())


def trial_splits(trials: pd.DataFrame, settings: SplitSettings = SPLITS) -> pd.DataFrame:
    """One split assignment per trial, with every outcome of a trial staying together."""
    frame = trials.drop_duplicates("nct_id")[["nct_id", "area"]]
    frame = frame.assign(stratum=strata(frame["area"], settings))
    holdout_share = 1.0 - settings.train_share
    train, holdout = train_test_split(frame, test_size=holdout_share, stratify=frame["stratum"],
                                      random_state=settings.seed)
    validation, test = train_test_split(
        holdout, test_size=1.0 - settings.validation_share / holdout_share,
        stratify=holdout["stratum"], random_state=settings.seed)
    labeled = pd.concat([train.assign(split="train"), validation.assign(split="validation"),
                         test.assign(split="test")])
    return labeled[["nct_id", "stratum", "split"]].sort_values("nct_id", ignore_index=True)


if __name__ == "__main__":
    directories()
    splits = trial_splits(pd.read_parquet(PATHS.data / "trials.parquet"))
    splits.to_parquet(PATHS.data / "splits.parquet", index=False)
    print(f"trials {splits['split'].value_counts().to_dict()} "
          f"strata {splits['stratum'].nunique()}")
