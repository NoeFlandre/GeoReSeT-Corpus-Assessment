"""Score the collected results, write the card and publish everything in one commit.

The commit replaces the earlier runs: their folders are deleted, and the new
results go to ``data/`` with ``metrics.parquet`` and the README at the root.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset_corpus_assessment.card import render
from georeset_corpus_assessment.scoring import PREFIXES, score_prefixes, summarize
from georeset_corpus_assessment.workqueue import item_index
from georeset_corpus_assessment.worldmap import draw

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend
    from georeset_corpus_assessment.worldmap import Ring

OLD_FOLDERS = ("georeset-results/", "georeset-results-10k-merged/")
DATA_FOLDER = "data"
MAP = "assets/worldmap.png"
EXTRAS = ("metrics.parquet", "README.md", MAP)


def result_files(results: Path) -> list[Path]:
    """Return the item result files, in item order."""
    files = [path for path in results.iterdir() if item_index(path.name) is not None]
    return sorted(files, key=lambda path: path.name)


@dataclass(frozen=True)
class CardInputs:
    """What the card needs besides the results: legend, land outlines, pool size."""

    legend: Legend
    rings: list[Ring]
    pool: int


def finalize(
    results: Path,
    out: Path,
    inputs: CardInputs,
    prefixes: tuple[int, ...] = PREFIXES,
) -> pl.DataFrame:
    """Write the metrics, the world map and the README to ``out``; return metrics."""
    rows = pl.read_parquet(result_files(results)).sort("position")
    metrics = score_prefixes(rows, inputs.legend, prefixes)
    out.mkdir(parents=True, exist_ok=True)
    metrics.write_parquet(out / "metrics.parquet")
    draw(rows, inputs.rings, out / MAP)
    card = render(metrics, summarize(rows), inputs.legend, inputs.pool)
    (out / "README.md").write_text(card, encoding="utf-8")
    return metrics


def _present(folder: str, existing: list[str]) -> bool:
    return any(name.startswith(folder) for name in existing)


def operations(
    results: Path, out: Path, existing: list[str]
) -> list[CommitOperationAdd | CommitOperationDelete]:
    """Return the commit: delete the old runs still present, add data and card."""
    deletes = [
        CommitOperationDelete(path_in_repo=folder)
        for folder in OLD_FOLDERS
        if _present(folder, existing)
    ]
    data = [
        CommitOperationAdd(f"{DATA_FOLDER}/{path.name}", str(path))
        for path in result_files(results)
    ]
    extras = [CommitOperationAdd(name, str(out / name)) for name in EXTRAS]
    return [*deletes, *data, *extras]
