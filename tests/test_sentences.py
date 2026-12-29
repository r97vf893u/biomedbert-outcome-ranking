import pandas as pd
import pytest

from src.sentences import sentence_bounds, sentence_table


@pytest.mark.parametrize("text, expected", [
    ("One here. Two here.", ["One here.", "Two here."]),
    ("Data ran to 1994. Periodontal loss rose.", ["Data ran to 1994.", "Periodontal loss rose."]),
    ("They took 20 mg. Patients improved.", ["They took 20 mg.", "Patients improved."]),
    ("It resolved in 36 h. Six relapsed.", ["It resolved in 36 h.", "Six relapsed."]),
    ("P was 0.05. The rest held.", ["P was 0.05.", "The rest held."]),
    ("Did it work? Yes! (It did.) Good.", ["Did it work?", "Yes!", "(It did.)", "Good."]),
    ("Growth of S. pyogenes fell.", ["Growth of S. pyogenes fell."]),
    ("Drug A vs. Placebo by Dr. Smith.", ["Drug A vs. Placebo by Dr. Smith."]),
    ("An i.v. infusion ran.", ["An i.v. infusion ran."]),
    ("1. Patients were told. 2. They left.", ["1. Patients were told.", "2. They left."]),
    ("  Padded text.  ", ["Padded text."]),
    ("No final mark", ["No final mark"]),
    (" \n ", []),
    ("", []),
])
def test_segmentation(text, expected):
    assert [text[start:end] for start, end in sentence_bounds(text)] == expected


def test_text_outside_the_bounds_is_blank():
    text = " Risk fell (P < 0.05).  It rose.\nNo. 5 left the study. "
    bounds = sentence_bounds(text)
    covered = {position for start, end in bounds for position in range(start, end)}
    assert not "".join(text[i] for i in range(len(text)) if i not in covered).strip()
    assert sum(end - start for start, end in bounds) == len(covered)


def test_identifiers_are_unique_across_sections():
    abstracts = pd.DataFrame({"pmid": ["7", "7"], "section_index": [0, 1],
                              "category": ["METHODS", "RESULTS"], "text": ["A one. A two."] * 2})
    table = sentence_table(abstracts)
    assert table["sentence_id"].tolist() == ["7-0-0", "7-0-1", "7-1-0", "7-1-1"]
    assert table["category"].tolist() == ["METHODS"] * 2 + ["RESULTS"] * 2
