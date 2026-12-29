"""Sentence segmentation of the abstract sections."""

import re
from itertools import pairwise

import pandas as pd

from src.config import PATHS, directories

BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
TOKEN = re.compile(r"[\w.\-]*$")
ABBREVIATIONS = frozenset({
    "no", "nos", "vs", "cf", "fig", "figs", "eq", "ref", "refs", "approx", "al", "dr", "prof",
    "st", "inc", "ltd", "jr", "sr", "etc", "i.e", "e.g", "u.s", "ca",
})
COLUMNS = ["sentence_id", "pmid", "category", "text"]


def false_boundary(text: str, start: int, match: re.Match) -> bool:
    """True when the punctuation closes an abbreviation or a list number, not the sentence."""
    if text[match.end():match.end() + 1].islower():
        return True
    if text[match.start() - 1] != ".":
        return False
    body = text[start:match.start() - 1].lstrip()
    token = TOKEN.search(body).group()
    listed = token == body and (token.isdigit() or len(token) == 1)
    return listed or token.lower() in ABBREVIATIONS


def sentence_bounds(text: str) -> list[tuple[int, int]]:
    """Character bounds of each sentence, leaving out the whitespace between sentences."""
    starts = [0]
    for match in BOUNDARY.finditer(text):
        if not false_boundary(text, starts[-1], match):
            starts.append(match.end())
    bounds = []
    for start, end in pairwise([*starts, len(text)]):
        piece = text[start:end]
        if piece.strip():
            bounds.append((end - len(piece.lstrip()), start + len(piece.rstrip())))
    return bounds


def sentence_table(abstracts: pd.DataFrame) -> pd.DataFrame:
    """One row per sentence of every abstract section."""
    rows = [(f"{section.pmid}-{section.section_index}-{order}", section.pmid, section.category,
             section.text[start:end])
            for section in abstracts.itertuples()
            for order, (start, end) in enumerate(sentence_bounds(section.text))]
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    directories()
    sentences = sentence_table(pd.read_parquet(PATHS.data / "abstracts.parquet"))
    sentences.to_parquet(PATHS.data / "sentences.parquet", index=False)
    per_abstract = sentences.groupby("pmid").size()
    print(f"sentences {len(sentences)} abstracts {per_abstract.size} "
          f"per abstract median {per_abstract.median():.0f} maximum {per_abstract.max()}")
