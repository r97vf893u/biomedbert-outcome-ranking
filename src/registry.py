"""Registered primary outcomes of trials that cite one result publication of their own."""

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from src.config import NETWORK, PATHS, REGISTRY, Paths, RegistrySettings, directories
from src.transfer import complete_write, network_session

STUDY_COLUMNS = ["nct_id", "area", "mapped", "pmids", "outcomes"]
TRIAL_COLUMNS = ["nct_id", "outcome_index", "outcome_measure", "outcome_description",
                 "pmid", "area"]


def page_payload(session, token: str | None, settings: RegistrySettings) -> dict:
    """One page of study records from the registry."""
    params = {"query.term": settings.term, "fields": ",".join(settings.modules),
              "pageSize": settings.page_size}
    if token:
        params["pageToken"] = token
    response = session.get(settings.endpoint, params=params, timeout=NETWORK.timeout)
    response.raise_for_status()
    return response.json()


def registry_pages(settings: RegistrySettings = REGISTRY, paths: Paths = PATHS) -> list[Path]:
    """Every page of the query on disk, continuing an interrupted pull from its last token."""
    query = json.dumps([settings.term, settings.modules, settings.page_size])
    directory = paths.cache / "registry" / hashlib.sha256(query.encode()).hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    pages = sorted(directory.glob("page_*.json"))
    token = json.loads(pages[-1].read_text()).get("nextPageToken") if pages else None
    session = network_session()
    while token or not pages:
        payload = page_payload(session, token, settings)
        path = directory / f"page_{len(pages):04d}.json"
        with complete_write(path) as partial:
            partial.write_text(json.dumps(payload))
        pages.append(path)
        token = payload.get("nextPageToken")
        time.sleep(settings.pause)
    return pages


def study_record(study: dict) -> tuple:
    """Identifier, condition area, cited result publications, and primary outcomes of a study."""
    protocol = study["protocolSection"]
    references = protocol.get("referencesModule", {}).get("references", [])
    pmids = sorted({str(reference["pmid"]) for reference in references
                    if reference.get("type") == "RESULT" and reference.get("pmid")})
    meshes = study.get("derivedSection", {}).get("conditionBrowseModule", {}).get("meshes", [])
    terms = [mesh["term"] for mesh in meshes if mesh.get("term")]
    conditions = protocol.get("conditionsModule", {}).get("conditions", [])
    area = next(iter(terms + conditions), "").strip().lower() or "unspecified"
    outcomes = [(outcome["measure"].strip(), outcome.get("description", "").strip())
                for outcome in protocol.get("outcomesModule", {}).get("primaryOutcomes", [])
                if outcome.get("measure", "").strip()]
    return protocol["identificationModule"]["nctId"], area, bool(terms), pmids, outcomes


def study_table(pages: list[Path]) -> pd.DataFrame:
    """One row per study across every stored page."""
    records = [study_record(study) for page in pages
               for study in json.loads(page.read_text()).get("studies", [])]
    return pd.DataFrame(records, columns=STUDY_COLUMNS).drop_duplicates("nct_id")


def eligible_studies(studies: pd.DataFrame):
    """Studies whose one result publication belongs to them only, with the count at each filter."""
    cited = studies["pmids"].explode().dropna()
    shared = cited[cited.duplicated(keep=False)]
    outcomes = studies["outcomes"].str.len() > 0
    single = outcomes & (studies["pmids"].str.len() == 1)
    exclusive = single & ~studies["pmids"].str[0].isin(shared)
    flow = [("trials matching the registry query", len(studies)),
            ("trials with a primary outcome", int(outcomes.sum())),
            ("trials citing one result publication", int(single.sum())),
            ("trials whose publication no other trial cites", int(exclusive.sum()))]
    return studies[exclusive], flow


def trial_table(studies: pd.DataFrame, settings: RegistrySettings = REGISTRY):
    """Primary outcomes of a random sample of eligible trials, with the cohort flow."""
    eligible, flow = eligible_studies(studies)
    sampled = eligible.sort_values("nct_id").sample(n=min(settings.trials, len(eligible)),
                                                    random_state=settings.seed)
    rows = [(trial.nct_id, index, measure, description, trial.pmids[0], trial.area)
            for trial in sampled.itertuples()
            for index, (measure, description) in enumerate(trial.outcomes)]
    flow = flow + [("trials sampled", len(sampled)), ("primary outcomes", len(rows))]
    return (pd.DataFrame(rows, columns=TRIAL_COLUMNS),
            pd.DataFrame(flow, columns=["stage", "count"]))


if __name__ == "__main__":
    directories()
    studies = study_table(registry_pages())
    trials, flow = trial_table(studies)
    trials.to_parquet(PATHS.data / "trials.parquet", index=False)
    flow.to_csv(PATHS.metrics / "registry_flow.csv", index=False)
    print(f"trials matched {len(studies)} sampled {trials['nct_id'].nunique()} "
          f"outcomes {len(trials)} mapped condition share {studies['mapped'].mean():.3f}")
