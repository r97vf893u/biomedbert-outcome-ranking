"""Ranked candidate sentences, written in one format for the model and both baselines."""

import argparse

import numpy as np
import pandas as pd

from src.config import EVAL, PATHS, SYSTEMS, directories
from src.encoder import model_scores
from src.lexical import lexical_scores
from src.pairs import split_texts


def ranking_table(pairs: pd.DataFrame, scores: np.ndarray, seed: int = EVAL.seed) -> pd.DataFrame:
    """Candidates ordered within each query, with equal scores placed in random order."""
    if not np.isfinite(scores).all():
        raise ValueError("scores hold a value that is not finite")
    frame = pairs[["query_id", "sentence_id", "label"]].assign(
        score=scores, tie=np.random.default_rng(seed).random(len(pairs)))
    frame = frame.sort_values(["query_id", "score", "tie"], ascending=[True, False, True],
                              ignore_index=True)
    frame["rank"] = frame.groupby("query_id").cumcount() + 1
    return frame.drop(columns="tie")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    arguments = parser.parse_args()
    directories()
    texts = split_texts(arguments.split)
    checkpoints = {"pretrained": EVAL.pretrained, "model": PATHS.checkpoints / "best"}
    scores = (lexical_scores(texts) if arguments.system == "lexical"
              else model_scores(texts, checkpoints[arguments.system]))
    target = PATHS.metrics / f"ranking_{arguments.system}_{arguments.split}.parquet"
    ranking_table(texts, scores).to_parquet(target, index=False)
    print(f"{target.name} queries {texts['query_id'].nunique()} pairs {len(texts)}")
