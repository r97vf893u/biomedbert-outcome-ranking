"""Controlled comparisons against the reference configuration, outside the headline result."""

from dataclasses import dataclass, replace
from functools import lru_cache

import pandas as pd

from evaluation.metrics import item_records, metric_names
from evaluation.significance import bootstrap_table, paired_records
from src.config import (ABLATIONS, MODEL, PAIRS, PATHS, AblationSettings, ModelSettings,
                        PairSettings, Paths, directories)
from src.encoder import bundle_reset, model_scores
from src.pairs import candidate_sentences, labeled_pairs, pair_texts, query_frame, training_pairs
from src.ranking import ranking_table
from src.train import fine_tune


@dataclass(frozen=True)
class Study:
    names: tuple
    pairs: PairSettings = PAIRS
    model: ModelSettings = MODEL


STUDIES = {
    "encoder_choice": Study(("biomedical", "general"),
                            model=replace(MODEL, name=ABLATIONS.general_encoder)),
    "negative_sampling": Study(("area_matched", "random"), pairs=replace(PAIRS, hard_share=0.0)),
    "input_scope": Study(("title_and_description", "title_only"),
                         pairs=replace(PAIRS, include_description=False)),
}


@lru_cache(maxsize=2)
def variant_texts(settings: PairSettings, paths: Paths = PATHS) -> pd.DataFrame:
    """Pairs of every split rebuilt under the settings a study varies."""
    trials, splits, sentences = (pd.read_parquet(paths.data / f"{name}.parquet")
                                 for name in ("trials", "splits", "sentences"))
    queries = query_frame(trials, splits, settings)
    pairs, _ = labeled_pairs(queries, candidate_sentences(sentences, trials, splits, settings),
                             settings)
    return pair_texts(pairs, queries, sentences)


def variant_records(name: str, study: Study, settings: AblationSettings = ABLATIONS,
                    paths: Paths = PATHS) -> pd.DataFrame:
    """Per item records of one variant, trained once per seed and scored on the standard pools."""
    drawn = variant_texts(study.pairs, paths)
    standard = replace(PAIRS, include_description=study.pairs.include_description)
    pools = variant_texts(standard, paths)
    training = training_pairs(drawn[drawn["split"] == "train"], study.pairs)
    validation, test = (pools[pools["split"] == split] for split in ("validation", "test"))
    runs = []
    for seed in settings.seeds:
        model = replace(study.model, seed=seed)
        checkpoint = fine_tune(training, validation, paths.ablations / f"{name}_seed{seed}", model)
        ranking = ranking_table(test, model_scores(test, checkpoint, model))
        runs.append(item_records(ranking).assign(seed=seed))
        bundle_reset()
    records = pd.concat(runs, ignore_index=True)
    records.to_parquet(paths.ablations / f"items_{name}.parquet", index=False)
    return records


def study_table(reference: pd.DataFrame, variant: pd.DataFrame, names: tuple) -> pd.DataFrame:
    """Paired bootstrap on seed averaged records, beside the range of each metric across seeds."""
    metrics = metric_names(reference)
    averaged = [runs.groupby(["query_id", "trial_id"], as_index=False)[metrics].mean()
                for runs in (reference, variant)]
    table = bootstrap_table(paired_records(*averaged), names)
    for name, runs in zip(names, (reference, variant)):
        means = runs.groupby("seed")[metrics].mean()
        table[f"seed_range_{name}"] = (means.max() - means.min()).to_numpy()
    return table


if __name__ == "__main__":
    directories()
    reference = variant_records("reference", Study(("reference",)))
    for name, study in STUDIES.items():
        table = study_table(reference, variant_records(name, study), study.names)
        table.to_csv(PATHS.ablations / f"{name}.csv", index=False)
        row = table.set_index("metric").loc["reciprocal_rank"]
        print(f"{name} reciprocal rank difference {row['delta']:.4f} "
              f"interval {row['low']:.4f} to {row['high']:.4f} adjusted p {row['p_holm']:.2g}")
