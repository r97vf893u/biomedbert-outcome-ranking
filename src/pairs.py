"""Labeled candidate pools of one registered outcome against own and outside sentences."""

import numpy as np
import pandas as pd

from src.config import AMBIGUOUS, PAIRS, PATHS, REPORTING, PairSettings, Paths, directories

EMPTY = np.empty(0, dtype=int)
PAIR_COLUMNS = ["query_id", "sentence_id", "label", "source", "split"]


def outcome_text(frame: pd.DataFrame, settings: PairSettings = PAIRS) -> pd.Series:
    """Registered outcome as the model reads it, with the description appended when in scope."""
    measure = frame["outcome_measure"]
    if not settings.include_description:
        return measure
    description = frame["outcome_description"]
    return measure + (". " + description).where(description.str.len() > 0, "")


def query_frame(trials: pd.DataFrame, splits: pd.DataFrame,
                settings: PairSettings = PAIRS) -> pd.DataFrame:
    """One row per registered primary outcome, carrying the text presented to the model."""
    frame = trials.merge(splits[["nct_id", "split"]], on="nct_id", validate="m:1")
    frame["outcome_text"] = outcome_text(frame, settings)
    frame["query_id"] = frame["nct_id"] + "-" + frame["outcome_index"].astype(str)
    return frame[["query_id", "pmid", "outcome_text", "area", "split"]]


def trial_ids(query_id: pd.Series) -> pd.Series:
    """Trial each query belongs to, recovered from the identifier query_frame builds."""
    return query_id.str.rsplit("-", n=1).str[0]


def candidate_sentences(sentences: pd.DataFrame, trials: pd.DataFrame, splits: pd.DataFrame,
                        settings: PairSettings = PAIRS) -> pd.DataFrame:
    """Sentences with a usable label and length, carrying the split and area of their trial."""
    link = trials.drop_duplicates("nct_id").merge(splits[["nct_id", "split"]], on="nct_id")
    usable = sentences[(sentences["text"].str.len() >= settings.min_sentence_chars)
                       & (sentences["category"] != AMBIGUOUS)]
    return usable.merge(link[["pmid", "area", "split"]], on="pmid", validate="m:1")


def sampled_indices(pool: np.ndarray, own: np.ndarray, taken: np.ndarray, count: int,
                    codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Distinct candidates from other publications, drawn without replacement."""
    if count <= 0 or pool.size == 0:
        return EMPTY
    size = min(count + own.size + taken.size, pool.size)
    drawn = pool[rng.choice(pool.size, size=size, replace=False)]
    outside = (codes[drawn] != codes[own[0]]) & ~np.isin(drawn, taken)
    return drawn[outside][:count]


def query_pool(own: np.ndarray, area_pool: np.ndarray, reporting: np.ndarray, codes: np.ndarray,
               settings: PairSettings, rng: np.random.Generator):
    """Every sentence of the linked abstract, followed by the outside candidates drawn for it."""
    room = max(settings.min_outside, settings.pool_size - own.size)
    area = sampled_indices(area_pool, own, EMPTY, round(room * settings.hard_share), codes, rng)
    other = sampled_indices(reporting, own, area, room - area.size, codes, rng)
    return (np.concatenate([own, area, other]),
            np.repeat(["self", "area", "random"], [own.size, area.size, other.size]))


def split_pools(queries: pd.DataFrame, sentences: pd.DataFrame, settings: PairSettings,
                rng: np.random.Generator):
    """Candidate pool for every query in one split, with the reason each skipped query fell out."""
    reports = (sentences["category"] == REPORTING).to_numpy()
    codes = pd.factorize(sentences["pmid"])[0]
    reporting = np.flatnonzero(reports)
    by_pmid = sentences.groupby("pmid").indices
    by_area = sentences[reports].groupby("area")
    by_area = {area: reporting[index] for area, index in by_area.indices.items()}
    skipped = {"no_usable_abstract": 0, "no_results_section": 0}
    identifiers, positions, sources = [], [], []
    for query in queries.itertuples():
        own = by_pmid.get(query.pmid, EMPTY)
        if not reports[own].any():
            skipped["no_results_section" if own.size else "no_usable_abstract"] += 1
            continue
        chosen, source = query_pool(own, by_area.get(query.area, EMPTY), reporting, codes,
                                    settings, rng)
        identifiers.append(query.query_id)
        positions.append(chosen)
        sources.append(source)
    if not positions:
        return pd.DataFrame(columns=PAIR_COLUMNS), skipped
    index, source = np.concatenate(positions), np.concatenate(sources)
    pools = sentences.iloc[index][["sentence_id", "split"]].assign(
        query_id=np.repeat(identifiers, [chosen.size for chosen in positions]),
        label=((source == "self") & reports[index]).astype(np.int8), source=source)
    return pools[PAIR_COLUMNS].reset_index(drop=True), skipped


def labeled_pairs(queries: pd.DataFrame, sentences: pd.DataFrame,
                  settings: PairSettings = PAIRS):
    """Pools for all three splits, with negatives never crossing a split boundary."""
    rng = np.random.default_rng(settings.seed)
    parts, flow = [], []
    for name in ("train", "validation", "test"):
        members = queries[queries["split"] == name]
        frame, skipped = split_pools(members, sentences[sentences["split"] == name], settings, rng)
        parts.append(frame)
        flow.append({"split": name, "outcomes": len(members), **skipped,
                     "pooled": frame["query_id"].nunique()})
    return (pd.concat([part for part in parts if len(part)], ignore_index=True),
            pd.DataFrame(flow))


def training_pairs(pairs: pd.DataFrame, settings: PairSettings = PAIRS) -> pd.DataFrame:
    """Training rows cut to a fixed number of negatives per query, with positives kept whole."""
    shuffled = pairs[pairs["label"] == 0].sample(frac=1.0, random_state=settings.seed)
    kept = shuffled.groupby("query_id").head(settings.train_negatives).index
    return pairs[(pairs["label"] == 1) | pairs.index.isin(kept)]


def pair_texts(pairs: pd.DataFrame, queries: pd.DataFrame, sentences: pd.DataFrame) -> pd.DataFrame:
    """Pairs with the outcome text and the sentence text attached."""
    texts = pairs.merge(queries[["query_id", "outcome_text"]], on="query_id", validate="m:1")
    texts = texts.merge(sentences[["sentence_id", "text"]], on="sentence_id", validate="m:1")
    if len(texts) != len(pairs):
        raise ValueError(f"pair join changed row count from {len(pairs)} to {len(texts)}")
    return texts


def cohort_flow(registry: pd.DataFrame, abstracts: pd.DataFrame, sentences: pd.DataFrame,
                pairs: pd.DataFrame) -> pd.DataFrame:
    """Units surviving each filter, from the registry query to the candidate pools."""
    reporting = abstracts.loc[abstracts["category"] == REPORTING, "pmid"].nunique()
    stages = [("publications with an abstract retrieved", abstracts["pmid"].nunique()),
              ("publications with a labeled results section", reporting),
              ("sentences segmented", len(sentences)),
              ("outcomes with a candidate pool", pairs["query_id"].nunique())]
    return pd.concat([registry, pd.DataFrame(stages, columns=["stage", "count"])],
                     ignore_index=True)


def split_texts(split: str, paths: Paths = PATHS) -> pd.DataFrame:
    """Stored pairs of one split with both texts attached."""
    pairs, queries, sentences = (pd.read_parquet(paths.data / f"{name}.parquet")
                                 for name in ("pairs", "queries", "sentences"))
    return pair_texts(pairs[pairs["split"] == split], queries, sentences)


if __name__ == "__main__":
    directories()
    trials, splits, abstracts, sentences = (
        pd.read_parquet(PATHS.data / f"{name}.parquet")
        for name in ("trials", "splits", "abstracts", "sentences"))
    queries = query_frame(trials, splits)
    pairs, flow = labeled_pairs(queries, candidate_sentences(sentences, trials, splits))
    queries.to_parquet(PATHS.data / "queries.parquet", index=False)
    pairs.to_parquet(PATHS.data / "pairs.parquet", index=False)
    flow.to_csv(PATHS.metrics / "pair_flow.csv", index=False)
    cohort_flow(pd.read_csv(PATHS.metrics / "registry_flow.csv"), abstracts, sentences,
                pairs).to_csv(PATHS.metrics / "cohort_flow.csv", index=False)
    sources = pairs.groupby("split")["source"].value_counts(normalize=True).unstack()
    sources.round(4).to_csv(PATHS.metrics / "candidate_sources.csv")
    pool = pairs.groupby("query_id")["label"].agg(["size", "sum"])
    print(f"pairs {len(pairs)} outcomes {len(pool)} "
          f"pool size {pool['size'].min()} to {pool['size'].max()} "
          f"positives per query median {pool['sum'].median():.0f}")
