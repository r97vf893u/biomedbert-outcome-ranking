"""BM25 baseline over the same pairs the model scores."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from src.config import LEXICAL, LexicalSettings


def bm25_weights(counts: sparse.csr_matrix, settings: LexicalSettings) -> sparse.csr_matrix:
    """BM25 weight of every term in every sentence, for counts with at least one term."""
    sentences = counts.shape[0]
    lengths = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
    appearances = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(1.0 + (sentences - appearances + 0.5) / (appearances + 0.5))
    rows = np.repeat(np.arange(sentences), np.diff(counts.indptr))
    normalizer = settings.k1 * (1.0 - settings.b + settings.b * lengths / lengths.mean())
    frequency = counts.data.astype(np.float64)
    values = idf[counts.indices] * frequency * (settings.k1 + 1.0) / (frequency + normalizer[rows])
    return sparse.csr_matrix((values, counts.indices, counts.indptr), shape=counts.shape)


def lexical_scores(pairs: pd.DataFrame, settings: LexicalSettings = LEXICAL) -> np.ndarray:
    """BM25 score of every pair, with term statistics taken from the candidate sentences."""
    sentences = pairs.drop_duplicates("sentence_id").set_index("sentence_id")["text"]
    queries = pairs.drop_duplicates("query_id").set_index("query_id")["outcome_text"]
    vectorizer = CountVectorizer()
    weights = bm25_weights(vectorizer.fit_transform(sentences), settings)
    terms = (vectorizer.transform(queries) > 0).astype(np.float64)
    matched = weights[sentences.index.get_indexer(pairs["sentence_id"])].multiply(
        terms[queries.index.get_indexer(pairs["query_id"])])
    return np.asarray(matched.sum(axis=1)).ravel()
