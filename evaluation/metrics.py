"""The single scoring implementation. Every other evaluation file imports from here."""

import numpy as np
import pandas as pd

from src.config import EVAL, EvalSettings
from src.pairs import trial_ids


def item_records(ranking: pd.DataFrame, settings: EvalSettings = EVAL) -> pd.DataFrame:
    """Reciprocal rank, success, and recall of every query, zero when it holds no positive."""
    if ranking.empty:
        raise ValueError("the ranking holds no candidates")
    frame = ranking.sort_values(["query_id", "rank"])
    query, label, rank = (frame[name].to_numpy() for name in ("query_id", "label", "rank"))
    starts = np.flatnonzero(np.concatenate(([True], query[1:] != query[:-1])))
    positives = np.add.reduceat(label, starts, dtype=np.int64)
    first = np.minimum.reduceat(np.where(label == 1, rank, np.inf), starts)
    records = pd.DataFrame({"query_id": query[starts], "positives": positives})
    records.insert(1, "trial_id", trial_ids(records["query_id"]))
    records["reciprocal_rank"] = 1.0 / first
    for k in settings.k_values:
        found = np.add.reduceat(label * (rank <= k), starts, dtype=np.int64)
        records[f"success_at_{k}"] = (found > 0).astype(np.int8)
        records[f"recall_at_{k}"] = found / np.maximum(positives, 1)
    return records


def metric_names(records: pd.DataFrame) -> list[str]:
    """Names of the columns that a summary averages."""
    return [name for name in records.columns
            if name == "reciprocal_rank" or name.startswith(("success_at_", "recall_at_"))]


def metric_ceiling(name: str, positives: np.ndarray) -> float:
    """Highest mean a perfect ranking could reach, given the positives of every query."""
    reachable = int(name.rsplit("_", 1)[1]) if name.startswith("recall_at_") else positives
    return float((np.minimum(reachable, positives) / np.maximum(positives, 1)).mean())


def summary_table(records: pd.DataFrame) -> pd.DataFrame:
    """Mean of every metric over queries, beside the mean that counts each trial once."""
    names = metric_names(records)
    by_trial = records.groupby("trial_id")[names].mean()
    return pd.DataFrame({"metric": names,
                         "value": records[names].mean().to_numpy(),
                         "trial_value": by_trial.mean().to_numpy(),
                         "ceiling": [metric_ceiling(name, records["positives"].to_numpy())
                                     for name in names],
                         "queries": len(records), "trials": records["trial_id"].nunique()})
