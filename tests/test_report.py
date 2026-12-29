import pandas as pd
import pytest

from evaluation.report import first_misses, pool_difficulty, written_report
from src.config import BASELINES, SYSTEMS, PairSettings, Paths, directories

QUERIES = ["q1", "q1", "q1", "q2", "q2", "q2", "q3", "q3", "q3"]
SENTENCES = ["a", "b", "c"] * 3
SOURCES = ["self", "area", "random", "self", "random", "random", "self", "area", "area"]


@pytest.fixture
def paths(tmp_path):
    paths = Paths(tmp_path)
    directories(paths)
    keys = {"query_id": QUERIES, "sentence_id": SENTENCES}
    pd.DataFrame({**keys, "source": SOURCES}).to_parquet(paths.data / "pairs.parquet")
    for system, first in (("lexical", "a"), ("pretrained", "b"), ("model", "c")):
        frame = pd.DataFrame({**keys, "label": [1, 0, 0] + [0, 0, 1] * 2})
        frame["rank"] = (frame["sentence_id"] != first) + 1
        frame.to_parquet(paths.metrics / f"ranking_{system}_test.parquet")
        pd.DataFrame({"query_id": ["q3", "q1", "q2"], "reciprocal_rank": [0.3, 0.1, 0.2]}
                     ).to_parquet(paths.metrics / f"items_{system}_test.parquet")
    return paths


def test_first_misses_by_source(paths):
    table = first_misses("test", paths).set_index("source")
    assert table.to_dict() == {"lexical": {"area": 0, "random": 0, "self": 2},
                               "pretrained": {"area": 2, "random": 1, "self": 0},
                               "model": {"area": 0, "random": 1, "self": 0}}


@pytest.mark.parametrize("share, groups", [
    (0.5, {"all": [0.2, 2], "none": [0.2, 1]}),
    (1.0, {"all": [0.3, 1], "none": [0.2, 1], "part": [0.1, 1]})])
def test_pools_grouped_by_area_share(paths, share, groups):
    table = pool_difficulty("test", paths, PairSettings(hard_share=share)).set_index("area share")
    assert table["model"].to_dict() == pytest.approx({name: row[0] for name, row in groups.items()})
    assert table["outcomes"].to_dict() == {name: row[1] for name, row in groups.items()}


def test_report_holds_every_table_and_figure(paths):
    metric = ["reciprocal_rank", "success_at_1"]
    summary = pd.DataFrame({"metric": metric, "value": [0.4, 0.2], "ceiling": [0.9, 1.0]})
    tests = pd.DataFrame({"metric": metric, "delta": [0.4, 0.2], "low": [0.3, 0.1],
                          "high": [0.5, 0.3]})
    stored = {**{f"summary_{system}_test": summary for system in SYSTEMS},
              **{f"{label}_{name}_test": tests for label in ("bootstrap", "mcnemar")
                 for name in BASELINES},
              **{name: pd.DataFrame({"count": [1]}) for name in ("cohort_flow", "pair_flow")}}
    for name, table in stored.items():
        table.to_csv(paths.metrics / f"{name}.csv", index=False)
    pd.DataFrame({"epoch": [1, 2], "train_loss": [0.5, 0.4], "validation_loss": [0.3, 0.4]}
                 ).to_csv(paths.checkpoints / "training_curve.csv", index=False)
    assert written_report("test", paths).read_text().count("\n## ") == 9
    assert len(list(paths.figures.glob("*.png"))) == 3
