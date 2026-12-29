"""Assembles the stored tables into one report and its figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import BASELINES, PAIRS, PATHS, SYSTEMS, PairSettings, Paths, directories


def headline_table(split: str, paths: Paths = PATHS) -> pd.DataFrame:
    """Every system side by side on one split, beside the ceiling of each metric."""
    stored = {system: pd.read_csv(paths.metrics / f"summary_{system}_{split}.csv",
                                  index_col="metric") for system in SYSTEMS}
    table = pd.DataFrame({system: frame["value"] for system, frame in stored.items()})
    return table.assign(ceiling=stored["model"]["ceiling"])


def first_misses(split: str, paths: Paths = PATHS) -> pd.DataFrame:
    """Source of the sentence each system placed first when that sentence was not a positive."""
    keys = ["query_id", "sentence_id"]
    sources = pd.read_parquet(paths.data / "pairs.parquet", columns=[*keys, "source"])
    counts = {}
    for system in SYSTEMS:
        ranking = pd.read_parquet(paths.metrics / f"ranking_{system}_{split}.parquet")
        missed = ranking[(ranking["rank"] == 1) & (ranking["label"] == 0)]
        counts[system] = missed.merge(sources, on=keys, validate="1:1")["source"].value_counts()
    return pd.DataFrame(counts).fillna(0).astype(int).rename_axis("source").reset_index()


def pool_difficulty(split: str, paths: Paths = PATHS,
                    settings: PairSettings = PAIRS) -> pd.DataFrame:
    """Mean reciprocal rank by how much of the requested area share each pool reached."""
    pairs = pd.read_parquet(paths.data / "pairs.parquet", columns=["query_id", "source"])
    counts = pairs.groupby("query_id")["source"].value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=["area", "random"], fill_value=0)
    requested = (counts.sum(axis=1) * settings.hard_share).round()
    reached = pd.Series(np.select([counts["area"] == 0, counts["area"] < requested],
                                  ["none", "part"], "all"), index=counts.index)
    ranks = pd.DataFrame({system: pd.read_parquet(
        paths.metrics / f"items_{system}_{split}.parquet",
        columns=["query_id", "reciprocal_rank"]).set_index("query_id")["reciprocal_rank"]
        for system in SYSTEMS})
    grouped = ranks.groupby(reached.reindex(ranks.index))
    return grouped.mean().assign(outcomes=grouped.size()).rename_axis("area share").reset_index()


def figure_saved(axes, name: str, paths: Paths) -> None:
    """Write one figure and close it."""
    axes.figure.tight_layout()
    axes.figure.savefig(paths.figures / name, dpi=200)
    plt.close(axes.figure)


def report_figures(table: pd.DataFrame, tests: dict, paths: Paths = PATHS) -> None:
    """Headline scores, paired differences with their intervals, and the training curve."""
    labels = table.index.str.replace("_", " ")
    axes = table[list(SYSTEMS)].set_axis(labels).plot(kind="barh", width=0.75, xlim=(0, 1),
                                                      xlabel="score", ylabel="", figsize=(6.5, 5))
    axes.invert_yaxis()
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False)
    figure_saved(axes, "metric_comparison.png", paths)
    axes = plt.subplots(figsize=(6, 4))[1]
    for offset, (baseline, frame) in zip(np.linspace(-0.15, 0.15, len(tests)), tests.items()):
        rows = np.arange(len(frame)) + offset
        points, = axes.plot(frame["delta"], rows, "o", label=f"model minus {baseline}")
        axes.hlines(rows, frame["low"], frame["high"], color=points.get_color())
    axes.axvline(0.0, color="black", linewidth=0.8)
    axes.set_yticks(np.arange(len(labels)), labels)
    axes.invert_yaxis()
    axes.set_xlabel("difference with bootstrap interval")
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    figure_saved(axes, "metric_delta.png", paths)
    curve = pd.read_csv(paths.checkpoints / "training_curve.csv", index_col="epoch")
    axes = curve.set_axis(["training", "validation"], axis=1).plot(
        marker="o", ylabel="balanced loss", xticks=curve.index, figsize=(5, 3.2))
    figure_saved(axes, "training_curve.png", paths)


def written_report(split: str, paths: Paths = PATHS) -> Path:
    """Markdown tables of the cohort, the scores, and the tests, held in one file."""
    table = headline_table(split, paths)
    stored = {label: {name: pd.read_csv(paths.metrics / f"{label}_{name}_{split}.csv")
                      for name in BASELINES} for label in ("bootstrap", "mcnemar")}
    report_figures(table, stored["bootstrap"], paths)
    tables = {f"{split.capitalize()} split": table.reset_index(),
              "Source of rank one misses": first_misses(split, paths),
              "Mean reciprocal rank by area share of the pool": pool_difficulty(split, paths),
              "Cohort": pd.read_csv(paths.metrics / "cohort_flow.csv"),
              "Candidate pools": pd.read_csv(paths.metrics / "pair_flow.csv"),
              **{f"Paired bootstrap over trials, model against {name}": frame
                 for name, frame in stored["bootstrap"].items()},
              **{f"Exact McNemar test, one outcome per trial, model against {name}": frame
                 for name, frame in stored["mcnemar"].items()}}
    sections = [f"## {title}\n\n{frame.to_markdown(index=False, floatfmt='.4g')}"
                for title, frame in tables.items()]
    text = "\n\n".join(["# Results", *sections]) + "\n"
    target = paths.metrics / f"report_{split}.md"
    target.write_text(text)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    directories()
    print(f"report {written_report(parser.parse_args().split).relative_to(PATHS.root)}")
