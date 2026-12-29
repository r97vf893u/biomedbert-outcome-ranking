"""Scores the stored rankings and writes the per item and summary tables."""

import argparse

import pandas as pd

from evaluation.metrics import item_records, summary_table
from src.config import PATHS, SYSTEMS, directories

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    split = parser.parse_args().split
    directories()
    for system in SYSTEMS:
        ranking = pd.read_parquet(PATHS.metrics / f"ranking_{system}_{split}.parquet")
        records = item_records(ranking)
        summary = summary_table(records)
        records.to_parquet(PATHS.metrics / f"items_{system}_{split}.parquet", index=False)
        summary.to_csv(PATHS.metrics / f"summary_{system}_{split}.csv", index=False)
        values = summary.set_index("metric")["value"]
        print(f"{system} queries {len(records)} reciprocal rank {values['reciprocal_rank']:.4f} "
              f"success at 1 {values['success_at_1']:.4f}")
