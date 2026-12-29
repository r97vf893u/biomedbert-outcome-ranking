import json

import pandas as pd
import pytest

from src import registry
from src.config import Paths, RegistrySettings

SETTINGS = RegistrySettings(trials=2, pause=0.0)


def study(nct_id, pmids, measures=("Mortality",), meshes=(), conditions=("Heart Failure",)):
    references = [{"type": "RESULT", "pmid": pmid} for pmid in pmids]
    return {"protocolSection": {
        "identificationModule": {"nctId": nct_id},
        "conditionsModule": {"conditions": list(conditions)},
        "outcomesModule": {"primaryOutcomes": [{"measure": measure} for measure in measures]},
        "referencesModule": {"references": [*references, {"type": "BACKGROUND", "pmid": "9"},
                                            {"type": "RESULT", "citation": "no identifier"}]}},
        "derivedSection": {"conditionBrowseModule": {
            "meshes": [{"id": "D1", "term": term} for term in meshes]}}}


def study_frame(*studies):
    return pd.DataFrame([registry.study_record(item) for item in studies],
                        columns=registry.STUDY_COLUMNS)


@pytest.mark.parametrize("meshes, conditions, area", [
    (("Breast Neoplasms",), ("breast cancer",), "breast neoplasms"),
    ((), ("Breast Cancer", "Pain"), "breast cancer"),
    ((), (), "unspecified"),
])
def test_condition_area(meshes, conditions, area):
    assert registry.study_record(study("NCT1", ["1"], meshes=meshes,
                                       conditions=conditions))[1] == area


def test_only_result_references_count():
    assert registry.study_record(study("NCT1", ["2", "2"]))[3] == ["2"]


def test_sparse_study():
    record = registry.study_record({"protocolSection": {"identificationModule": {"nctId": "N"}}})
    assert record == ("N", "unspecified", False, [], [])


def test_study_on_two_pages_counts_once(tmp_path):
    pages = [tmp_path / name for name in ("first", "second")]
    for page, names in zip(pages, (("NCT1", "NCT2"), ("NCT2", "NCT3"))):
        page.write_text(json.dumps({"studies": [study(name, ["1"]) for name in names]}))
    assert registry.study_table(pages)["nct_id"].tolist() == ["NCT1", "NCT2", "NCT3"]


def test_eligibility_filters():
    studies = study_frame(study("NCT1", ["1"]), study("NCT2", ["2", "3"]), study("NCT3", ["3"]),
                          study("NCT4", ["4"], measures=(" ",)), study("NCT5", []))
    eligible, flow = registry.eligible_studies(studies)
    assert eligible["nct_id"].tolist() == ["NCT1"]
    assert [count for _, count in flow] == [5, 4, 2, 1]


def test_sample_ignores_registry_order():
    studies = [study(f"NCT{index}", [str(index)], measures=("a", "b")) for index in range(6)]
    first, flow = registry.trial_table(study_frame(*studies), SETTINGS)
    second, _ = registry.trial_table(study_frame(*studies[::-1]), SETTINGS)
    pd.testing.assert_frame_equal(first, second)
    assert first["nct_id"].nunique() == 2 and len(first) == 4
    assert flow["count"].tolist()[-2:] == [2, 4]


def test_interrupted_pull_continues(tmp_path, monkeypatch):
    served = {None: {"studies": [], "nextPageToken": "a"}, "a": {"studies": []}}
    requested = []

    def page(session, token, settings):
        requested.append(token)
        if requested == [None, "a"]:
            raise ConnectionError
        return served[token]

    monkeypatch.setattr(registry, "page_payload", page)
    with pytest.raises(ConnectionError):
        registry.registry_pages(SETTINGS, Paths(tmp_path))
    pages = registry.registry_pages(SETTINGS, Paths(tmp_path))
    assert registry.registry_pages(SETTINGS, Paths(tmp_path)) == pages
    assert requested == [None, "a", "a"]
    assert [json.loads(page.read_text()) for page in pages] == list(served.values())
