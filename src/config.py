"""Frozen settings and path anchors for every stage of the pipeline."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTING = "RESULTS"
AMBIGUOUS = "AMBIGUOUS"
BASELINES = ("lexical", "pretrained")
SYSTEMS = (*BASELINES, "model")


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def cache(self) -> Path:
        return self.results / "cache"

    @property
    def data(self) -> Path:
        return self.results / "data"

    @property
    def metrics(self) -> Path:
        return self.results / "metrics"

    @property
    def figures(self) -> Path:
        return self.results / "figures"

    @property
    def checkpoints(self) -> Path:
        return self.results / "checkpoints"

    @property
    def ablations(self) -> Path:
        return self.results / "ablations"


@dataclass(frozen=True)
class NetworkSettings:
    timeout: float = 60.0
    retries: int = 5
    backoff: float = 1.0


@dataclass(frozen=True)
class RegistrySettings:
    endpoint: str = "https://clinicaltrials.gov/api/v2/studies"
    term: str = "AREA[ReferenceType]RESULT AND AREA[StudyType]INTERVENTIONAL"
    modules: tuple = (
        "protocolSection.identificationModule",
        "protocolSection.conditionsModule",
        "protocolSection.outcomesModule",
        "protocolSection.referencesModule",
        "derivedSection.conditionBrowseModule",
    )
    page_size: int = 1000
    pause: float = 0.34
    trials: int = 10000
    seed: int = 7


@dataclass(frozen=True)
class AbstractSettings:
    endpoint: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    tool: str = "outcome-alignment"
    email: str = os.environ.get("NCBI_EMAIL", "")
    api_key: str = field(default=os.environ.get("NCBI_API_KEY", ""), repr=False)
    batch_size: int = 200

    @property
    def pause(self) -> float:
        """PubMed allows ten requests per second with a key and three without one."""
        return 0.11 if self.api_key else 0.34


@dataclass(frozen=True)
class SplitSettings:
    train_share: float = 0.70
    validation_share: float = 0.15
    seed: int = 11
    min_stratum: int = 12
    other_label: str = "other"


@dataclass(frozen=True)
class PairSettings:
    pool_size: int = 48
    min_outside: int = 12
    hard_share: float = 0.5
    min_sentence_chars: int = 25
    include_description: bool = True
    train_negatives: int = 8
    seed: int = 17


@dataclass(frozen=True)
class ModelSettings:
    name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    max_length: int = 256
    batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 3
    patience: int = 1
    warmup_share: float = 0.1
    max_grad_norm: float = 1.0
    log_every: int = 250
    workers: int = 4
    device: str = "auto"
    seed: int = 13


@dataclass(frozen=True)
class LexicalSettings:
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class AblationSettings:
    seeds: tuple = (13, 17, 23)
    general_encoder: str = "bert-base-uncased"


@dataclass(frozen=True)
class EvalSettings:
    pretrained: str = "ncbi/MedCPT-Cross-Encoder"
    k_values: tuple = (1, 3, 5, 10)
    resamples: int = 2000
    alpha: float = 0.05
    seed: int = 29


PATHS = Paths()
NETWORK = NetworkSettings()
REGISTRY = RegistrySettings()
ABSTRACTS = AbstractSettings()
SPLITS = SplitSettings()
PAIRS = PairSettings()
MODEL = ModelSettings()
LEXICAL = LexicalSettings()
ABLATIONS = AblationSettings()
EVAL = EvalSettings()


def directories(paths: Paths = PATHS) -> None:
    """Every directory the pipeline writes to."""
    for directory in (paths.cache, paths.data, paths.metrics, paths.figures,
                      paths.checkpoints, paths.ablations):
        directory.mkdir(parents=True, exist_ok=True)
