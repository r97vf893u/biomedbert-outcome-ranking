"""Abstracts of the linked publications, kept at the section level the publisher supplies."""

import hashlib
import re
import time
import xml.etree.ElementTree as ElementTree

import pandas as pd

from src.config import (ABSTRACTS, AMBIGUOUS, NETWORK, PATHS, REPORTING, AbstractSettings, Paths,
                        directories)
from src.transfer import complete_write, network_session

COLUMNS = ["pmid", "year", "section_index", "category", "text"]
FINDINGS = re.compile(r"\b(RESULT|FINDING)")
UNCLEAR = re.compile(r"METHOD|DESIGN|APPROACH|MEASURE|DISCUSSION|LIMITATION|CONCLUSION|"
                     r"INTERPRETATION|IMPLICATION|RECENT|ESTIMATED")
YEAR = re.compile(r"(?:19|20)\d{2}")


def pmid_batches(pmids: list[str], size: int) -> list[list[str]]:
    """Sorted batches, which keep the cache name of a repeated request stable."""
    ordered = sorted(set(pmids))
    return [ordered[start:start + size] for start in range(0, len(ordered), size)]


def batch_articles(session, batch: list[str], settings: AbstractSettings, paths: Paths) -> list:
    """Article elements of one batch, stored only after the response parses."""
    key = hashlib.sha256(",".join(batch).encode()).hexdigest()[:16]
    path = paths.cache / "pubmed" / f"{key}.xml"
    if path.exists():
        return ElementTree.parse(path).getroot().findall("PubmedArticle")
    payload = {"db": "pubmed", "id": ",".join(batch), "retmode": "xml",
               "tool": settings.tool, "email": settings.email}
    if settings.api_key:
        payload["api_key"] = settings.api_key
    response = session.post(settings.endpoint, data=payload, timeout=NETWORK.timeout)
    response.raise_for_status()
    articles = ElementTree.fromstring(response.content).findall("PubmedArticle")
    if not articles:
        raise ValueError(f"PubMed returned no article for a batch of {len(batch)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with complete_write(path) as partial:
        partial.write_bytes(response.content)
    time.sleep(settings.pause)
    return articles


def article_year(article: ElementTree.Element) -> int | None:
    """Publication year of the journal issue."""
    date = article.find(".//JournalIssue/PubDate")
    match = YEAR.search(" ".join(date.itertext())) if date is not None else None
    return int(match.group()) if match else None


def section_category(label: str, assigned: str) -> str:
    """Results only when the heading reports the results of the study and nothing else."""
    if FINDINGS.search(label):
        return AMBIGUOUS if UNCLEAR.search(label) else REPORTING
    if label and assigned == REPORTING:
        return AMBIGUOUS
    return assigned or label or "UNLABELED"


def article_rows(article: ElementTree.Element) -> list[dict]:
    """Section level rows for one article, empty when the article carries no abstract."""
    pmid = article.findtext("MedlineCitation/PMID")
    year = article_year(article)
    rows = []
    for index, part in enumerate(article.findall(".//Abstract/AbstractText")):
        text = " ".join("".join(part.itertext()).split())
        if text:
            category = section_category(part.get("Label", "").strip().upper(),
                                        part.get("NlmCategory", "").strip().upper())
            rows.append({"pmid": pmid, "year": year, "section_index": index,
                         "category": category, "text": text})
    return rows


def abstract_table(pmids: list[str], settings: AbstractSettings = ABSTRACTS,
                   paths: Paths = PATHS) -> pd.DataFrame:
    """Abstract sections for every requested publication identifier."""
    session = network_session()
    rows = [row for batch in pmid_batches(pmids, settings.batch_size)
            for article in batch_articles(session, batch, settings, paths)
            for row in article_rows(article)]
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(
        ["pmid", "section_index"], ignore_index=True)


if __name__ == "__main__":
    directories()
    trials = pd.read_parquet(PATHS.data / "trials.parquet")
    abstracts = abstract_table(trials["pmid"].tolist())
    abstracts.to_parquet(PATHS.data / "abstracts.parquet", index=False)
    print(f"publications {trials['pmid'].nunique()} with an abstract {abstracts['pmid'].nunique()}")
