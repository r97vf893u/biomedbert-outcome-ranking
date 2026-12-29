import numpy as np
import pandas as pd
import pytest

from src.config import PairSettings
from src.pairs import (candidate_sentences, cohort_flow, labeled_pairs, outcome_text, pair_texts,
                       query_frame, training_pairs)

SETTINGS = PairSettings(pool_size=9, min_outside=4, min_sentence_chars=5, seed=3)
SECTIONS = ["BACKGROUND", "METHODS", "RESULTS", "RESULTS", "CONCLUSIONS"]


def corpus(per_split=6, sections=SECTIONS):
    splits = [name for name in ("train", "validation", "test") for _ in range(per_split)]
    trials = pd.DataFrame([{
        "nct_id": f"NCT{index}", "outcome_index": outcome, "outcome_measure": f"measure {index}",
        "outcome_description": "", "pmid": str(100 + index),
        "area": ("cardiology", "oncology")[index % 2]}
        for index in range(len(splits)) for outcome in range(2)])
    sentences = pd.DataFrame([{
        "sentence_id": f"{pmid}-{order}", "pmid": pmid, "category": category,
        "text": f"{category} sentence of {pmid}."}
        for pmid in trials["pmid"].unique() for order, category in enumerate(sections)])
    assigned = pd.DataFrame({"nct_id": trials["nct_id"].unique(), "split": splits})
    return trials, assigned, sentences


def pools(trials, splits, sentences, settings=SETTINGS):
    queries = query_frame(trials, splits, settings)
    pairs, flow = labeled_pairs(
        queries, candidate_sentences(sentences, trials, splits, settings), settings)
    texts = pair_texts(pairs, queries, sentences)
    return texts.merge(queries[["query_id", "pmid", "area"]], on="query_id").merge(
        sentences.drop(columns="text"), on="sentence_id", suffixes=("", "_candidate")), flow


def test_labels_and_sources():
    pairs, _ = pools(*corpus())
    own = pairs["pmid"] == pairs["pmid_candidate"]
    reports = pairs["category"] == "RESULTS"
    assert (pairs["label"] == (own & reports)).all()
    assert ((pairs["source"] == "self") == own).all()
    assert reports[~own].all()
    assert own.groupby(pairs["query_id"]).sum().eq(len(SECTIONS)).all()
    assert not pairs.duplicated(["query_id", "sentence_id"]).any()


def test_area_negatives_match_the_condition():
    trials, splits, sentences = corpus()
    pairs, _ = pools(trials, splits, sentences)
    areas = pairs["pmid_candidate"].map(trials.drop_duplicates("pmid").set_index("pmid")["area"])
    matched = pairs["source"] == "area"
    assert (areas == pairs["area"])[matched].all()
    assert matched.groupby(pairs["query_id"]).sum().eq(2).all()


@pytest.mark.parametrize("pool_size, size", [(9, 9), (2, 9), (12, 12), (500, 15)])
def test_pool_size(pool_size, size):
    pairs, _ = pools(*corpus(), PairSettings(pool_size=pool_size, min_outside=4,
                                            min_sentence_chars=5))
    assert pairs.groupby("query_id").size().eq(size).all()


def test_candidates_stay_inside_their_split():
    trials, splits, sentences = corpus()
    pairs, flow = pools(trials, splits, sentences)
    owner = trials.drop_duplicates("pmid").merge(splits, on="nct_id").set_index("pmid")["split"]
    assert (pairs["pmid_candidate"].map(owner) == pairs["split"]).all()
    assert flow["pooled"].eq(12).all()


def test_skipped_queries_are_counted():
    trials, splits, sentences = corpus()
    unlabeled = (sentences["pmid"] == "100") & (sentences["category"] == "RESULTS")
    sentences = sentences[~unlabeled & (sentences["pmid"] != "101")]
    pairs, flow = pools(trials, splits, sentences)
    assert flow.loc[0, ["outcomes", "no_usable_abstract", "no_results_section",
                        "pooled"]].tolist() == [12, 2, 2, 8]
    assert not pairs["pmid"].isin(["100", "101"]).any()


def test_ambiguous_and_short_sentences_are_left_out():
    trials, splits, sentences = corpus(sections=[*SECTIONS, "AMBIGUOUS", "METHODS"])
    sentences.loc[sentences["sentence_id"].str.endswith("-6"), "text"] = "Tiny"
    pairs, _ = pools(trials, splits, sentences)
    assert not pairs["sentence_id"].str.endswith(("-5", "-6")).any()


@pytest.mark.parametrize("described, expected", [
    (True, ["Pain. At rest", "Death"]), (False, ["Pain", "Death"])])
def test_outcome_text(described, expected):
    frame = pd.DataFrame({"outcome_measure": ["Pain", "Death"],
                          "outcome_description": ["At rest", ""]})
    settings = PairSettings(include_description=described)
    assert outcome_text(frame, settings).tolist() == expected


@pytest.mark.parametrize("limit, kept", [(2, 2), (50, 7)])
def test_training_rows(limit, kept):
    pairs, _ = pools(*corpus())
    reduced = training_pairs(pairs, PairSettings(train_negatives=limit))
    assert reduced["label"].sum() == pairs["label"].sum()
    assert (reduced["label"] == 0).groupby(reduced["query_id"]).sum().eq(kept).all()


def test_cohort_flow_extends_the_registry_counts():
    registry = pd.DataFrame({"stage": ["trials"], "count": [9]})
    abstracts = pd.DataFrame({"pmid": ["1", "1", "2"], "category": ["RESULTS", "RESULTS", "NONE"]})
    pairs = pd.DataFrame({"query_id": ["q1", "q1", "q2", "q3"]})
    flow = cohort_flow(registry, abstracts, pd.DataFrame(index=range(5)), pairs)
    assert flow["count"].tolist() == [9, 2, 1, 5, 3]


def test_pools_repeat_under_one_seed():
    first, second = (pools(*corpus())[0] for _ in range(2))
    pd.testing.assert_frame_equal(first, second)


def test_missing_text_is_an_error():
    trials, splits, sentences = corpus()
    pairs = pd.DataFrame({"query_id": ["NCT0-0"], "sentence_id": ["absent"],
                          "label": np.int8([1])})
    with pytest.raises(ValueError, match="row count"):
        pair_texts(pairs, query_frame(trials, splits), sentences)
