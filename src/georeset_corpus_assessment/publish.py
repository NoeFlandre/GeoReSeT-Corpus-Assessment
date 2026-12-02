"""Score the collected results, write the card and publish everything in one commit.

The results go to ``data/`` with ``metrics.parquet``, the maps and the README;
each experiment folder given (``knn/``, ``knn_places/``) is uploaded under its name.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import polars as pl
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import render
from georeset_corpus_assessment.scoring import PREFIXES, score_prefixes, summarize
from georeset_corpus_assessment.workqueue import item_index
from georeset_corpus_assessment.worldmap import draw, draw_split

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from georeset_corpus_assessment.card import KnnResults, PlaceResults
    from georeset_corpus_assessment.legend import Legend
    from georeset_corpus_assessment.worldmap import Ring

DATA_FOLDER = "data"
MAP = "assets/worldmap.png"
KNN_MAP = "assets/knn_split.png"
EXTRAS = ("metrics.parquet", "README.md", "summary.json", MAP)
KEPT_AT_ROOT = ("README.md", ".gitattributes")
VARIANT_FOLDER = "landuse-"


def result_files(results: Path) -> list[Path]:
    """Return the item result files, in item order."""
    files = [path for path in results.iterdir() if item_index(path.name) is not None]
    return sorted(files, key=lambda path: path.name)


@dataclass(frozen=True)
class CardInputs:
    """What the card needs besides the results: legend, land, pool size, KNN."""

    legend: Legend
    rings: list[Ring]
    pool: int
    landuse: str
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND


def finalize(
    results: Path,
    out: Path,
    inputs: CardInputs,
    prefixes: tuple[int, ...] = PREFIXES,
) -> pl.DataFrame:
    """Write the metrics, maps, README and summary to ``out``; return the metrics."""
    rows = pl.read_parquet(result_files(results)).sort("position")
    metrics = score_prefixes(rows, inputs.legend, prefixes)
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    metrics.write_parquet(out / "metrics.parquet")
    draw(rows, inputs.rings, out / MAP)
    if inputs.knn:
        regions = inputs.knn.regions
        draw_split(
            regions.filter(~pl.col("test"))["parent"].to_list(),
            regions.filter(pl.col("test"))["parent"].to_list(),
            inputs.rings,
            out / KNN_MAP,
        )
    card = render(
        metrics,
        summary,
        inputs.legend,
        inputs.pool,
        knn=inputs.knn,
        places=inputs.places,
        landuse=inputs.landuse,
        labelling_round=inputs.labelling_round,
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    record = {
        "landuse": inputs.landuse,
        "labelling_round": inputs.labelling_round,
        "model": settings.MODEL_ID,
        "model_revision": settings.MODEL_REVISION,
        "pool": inputs.pool,
        "summary": asdict(summary),
    }
    (out / "summary.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return metrics


def variant_prefix(landuse: str, labelling_round: str = settings.DEFAULT_ROUND) -> str:
    """Return the folder of one land-use pool in the results dataset.

    Pools from the default round keep their folder name; others carry the round.
    """
    if labelling_round == settings.DEFAULT_ROUND:
        return f"{VARIANT_FOLDER}{landuse}/"
    return f"{VARIANT_FOLDER}{landuse}-{labelling_round}/"


def operations(
    results: Path, out: Path, folders: Sequence[Path] = (), prefix: str = ""
) -> list[CommitOperationAdd]:
    """Return the commit: data, metrics, card, the maps made, and each folder.

    Every path is placed under ``prefix``, the folder of one land-use pool.
    """
    uploads = _uploads(f"{prefix}{DATA_FOLDER}", result_files(results))
    uploads += _made(out, prefix)
    for folder in folders:
        uploads += _uploads(f"{prefix}{folder.name}", sorted(folder.glob("*.parquet")))
    return uploads


def legacy_deletions(paths: Iterable[str]) -> list[CommitOperationDelete]:
    """Return deletions of the root files that the pool folders replace."""
    legacy = [
        path
        for path in sorted(paths)
        if path not in KEPT_AT_ROOT and not path.startswith(VARIANT_FOLDER)
    ]
    return [CommitOperationDelete(path) for path in legacy]


def comparison_operations(readme: str) -> list[CommitOperationAdd]:
    """Return the root README, the comparison card of the two pools."""
    return [CommitOperationAdd("README.md", readme.encode("utf-8"))]


def _made(out: Path, prefix: str) -> list[CommitOperationAdd]:
    names = [name for name in (*EXTRAS, KNN_MAP) if (out / name).exists()]
    return [CommitOperationAdd(f"{prefix}{name}", str(out / name)) for name in names]


def _uploads(folder: str, paths: list[Path]) -> list[CommitOperationAdd]:
    return [CommitOperationAdd(f"{folder}/{path.name}", str(path)) for path in paths]
