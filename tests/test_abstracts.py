import xml.etree.ElementTree as ElementTree
from types import SimpleNamespace

import pytest

from src import abstracts
from src.config import AbstractSettings, Paths

ARTICLE = """<PubmedArticle><MedlineCitation><PMID>7</PMID><Article>
<Journal><JournalIssue><PubDate>{date}</PubDate></JournalIssue></Journal>
<Abstract><AbstractText Label="METHODS" NlmCategory="METHODS"> </AbstractText>
<AbstractText Label="FINDINGS">Risk was <i>P</i>&lt;0.05
 lower.</AbstractText></Abstract></Article>
<CommentsCorrectionsList><CommentsCorrections><PMID>8</PMID></CommentsCorrections>
</CommentsCorrectionsList></MedlineCitation></PubmedArticle>"""
DATED = ARTICLE.format(date="<Year>2004</Year><Month>Jan</Month>")


@pytest.mark.parametrize("label, assigned, category", [
    ("RESULTS", "RESULTS", "RESULTS"),
    ("RESULTS", "UNASSIGNED", "RESULTS"),
    ("FINDINGS", "", "RESULTS"),
    ("OUTCOMES AND RESULTS", "RESULTS", "RESULTS"),
    ("", "RESULTS", "RESULTS"),
    ("METHODS AND RESULTS", "RESULTS", "AMBIGUOUS"),
    ("RESULTS AND DISCUSSION", "CONCLUSIONS", "AMBIGUOUS"),
    ("MEASUREMENTS AND MAIN RESULTS", "RESULTS", "AMBIGUOUS"),
    ("APPROACH AND RESULTS", "RESULTS", "AMBIGUOUS"),
    ("RECENT FINDINGS", "RESULTS", "AMBIGUOUS"),
    ("ESTIMATED DATES FOR PRESENTING RESULTS", "RESULTS", "AMBIGUOUS"),
    ("SECONDARY OUTCOMES", "RESULTS", "AMBIGUOUS"),
    ("INTERVENTION", "METHODS", "METHODS"),
    ("FUNDING", "", "FUNDING"),
    ("", "", "UNLABELED"),
])
def test_section_category(label, assigned, category):
    assert abstracts.section_category(label, assigned) == category


def test_article_rows():
    assert abstracts.article_rows(ElementTree.fromstring(DATED)) == [
        {"pmid": "7", "year": 2004, "section_index": 1, "category": "RESULTS",
         "text": "Risk was P<0.05 lower."}]


@pytest.mark.parametrize("date, year", [
    ("<MedlineDate>1998 Dec-1999 Jan</MedlineDate>", 1998),
    ("<MedlineDate>Winter 2001</MedlineDate>", 2001),
    ("", None),
])
def test_article_year(date, year):
    article = ElementTree.fromstring(ARTICLE.format(date=date))
    assert abstracts.article_year(article) == year


def test_batches_ignore_order_and_repeats():
    assert abstracts.pmid_batches(["3", "1", "2", "1"], 2) == [["1", "2"], ["3"]]


@pytest.mark.parametrize("content, stored", [
    (f"<PubmedArticleSet>{DATED}</PubmedArticleSet>", 1), ("<PubmedArticleSet/>", 0),
    ("<PubmedArticleSet>", 0)])
def test_only_valid_batches_are_cached(tmp_path, monkeypatch, content, stored):
    calls = []

    def post(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(content=content.encode(), raise_for_status=lambda: None)

    monkeypatch.setattr(abstracts, "network_session", lambda: SimpleNamespace(post=post))
    monkeypatch.setattr(abstracts.time, "sleep", lambda seconds: None)
    for _ in range(2):
        if stored:
            assert len(abstracts.abstract_table(["7"], AbstractSettings(), Paths(tmp_path))) == 1
        else:
            with pytest.raises((ValueError, ElementTree.ParseError)):
                abstracts.abstract_table(["7"], AbstractSettings(), Paths(tmp_path))
    assert len(calls) == 2 - stored
    assert len(list(tmp_path.rglob("*.xml"))) == stored
