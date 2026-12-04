"""Photo evals sliced by how much each photo looks like a landscape.

Every photo of the photo dataset has a SigLIP2 landscape score (``scores/`` of
``NoeFlandre/GeoReSeT-geotagged-photos``): high for open views of the land, low for
close-ups, people, text and maps. The photos of an eval's sample are ranked by
that score and cut into equal parts, thirds and tenths, on the sample alone. Each
part is then scored as its own slice, with no new model run, for the language
model and the nearest neighbours at every k, the way ``breakdown`` slices by
source. Each photo folder gets two small tables under ``landscape/``:

- ``metrics.parquet``: micro and macro F1 of each part, at every level, with their
  95% bootstrap intervals, the part's size and its range of scores.
- ``gold_labels.parquet``: how often each class is the truth in each part. Parts
  are not reweighted to one class mix, so a score gap between them can come from
  easier classes as well as from better captions; this table shows by how much.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.breakdown import (
    ALL_SOURCES,
    BY_SOURCE_SCHEMA,
    breakdown,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

LANDSCAPE_DIR = "landscape"
LANDSCAPE_SCORES = f"{LANDSCAPE_DIR}/metrics.parquet"
LANDSCAPE_GOLD = f"{LANDSCAPE_DIR}/gold_labels.parquet"
# The chart of the root card, drawn from every photo pool's tables.
LANDSCAPE_FIGURE = "assets/landscape.png"
SCORE_MODEL = "google/siglip2-base-patch16-224"
# Each binning cuts the sample into this many parts of equal size.
BINNINGS = {"tercile": 3, "decile": 10}
SCORE_COLUMNS = [
    "binning",
    "bin",
    "score_low",
    "score_high",
    *(column for column in BY_SOURCE_SCHEMA if column != "source"),
]


@dataclass(frozen=True)
class Landscape:
    """A photo pool's scores per landscape-score bin, and the gold of each bin."""

    scores: pl.DataFrame
    gold: pl.DataFrame


def photo_scores(shard: pl.DataFrame) -> pl.DataFrame:
    """Return the ``id`` (``platform/photo_id``) and ``score`` of each scored photo."""
    return shard.select(
        pl.concat_str(
            [pl.col("platform"), pl.col("photo_id").cast(pl.String)], separator="/"
        ).alias("id"),
        pl.col("score_landscape").alias("score"),
    )


def score_bins(
    scores: pl.DataFrame, ids: pl.Series, binnings: Mapping[str, int] = BINNINGS
) -> pl.DataFrame:
    """Return the ``bin`` (from 1, lowest scores) of each photo of ``ids``, per binning.

    Bins are cut on the photos of ``ids`` alone, into parts of equal size; ties are
    broken by id, so the cut does not depend on row order.
    """
    sample = pl.DataFrame({"id": ids}).join(scores, on="id", how="left")
    missing = sample["score"].null_count()
    if missing:
        noun = "photo has" if missing == 1 else "photos have"
        message = f"{missing} {noun} no landscape score"
        raise ValueError(message)
    ranked = sample.sort(["score", "id"]).with_row_index("rank")
    return pl.concat(
        ranked.select(
            "id",
            "score",
            pl.lit(name).alias("binning"),
            (pl.col("rank") * parts // ranked.height + 1).cast(pl.Int64).alias("bin"),
        )
        for name, parts in binnings.items()
    )


def landscape(
    model: pl.DataFrame,
    knn: pl.DataFrame | None,
    scores: pl.DataFrame,
    legend: Legend,
) -> Landscape:
    """Score the model's and the neighbours' answers in each landscape-score bin.

    ``model`` and ``knn`` are as for ``breakdown``; the bins are cut on the model's
    sample, which holds the neighbours' test photos.
    """
    bins = score_bins(scores, model["id"])
    ranges = bins.group_by("binning", "bin").agg(
        score_low=pl.col("score").min(), score_high=pl.col("score").max()
    )
    parts = [
        (name, breakdown(model, knn, _as_sources(bins, name), legend))
        for name in BINNINGS
    ]
    metrics = pl.concat(_by_bin(name, part.by_source) for name, part in parts)
    gold = pl.concat(
        _by_bin(name, part.gold_labels.filter(pl.col("source") != ALL_SOURCES))
        for name, part in parts
    )
    return Landscape(
        metrics.join(ranges, on=["binning", "bin"])
        .select(SCORE_COLUMNS)
        .sort("binning", "method", "k", "bin", "level"),
        gold.sort("binning", "sample", "bin", "level", maintain_order=True),
    )


def _as_sources(bins: pl.DataFrame, binning: str) -> pl.DataFrame:
    """Return one binning's bins as the ``source`` of each photo."""
    return bins.filter(pl.col("binning") == binning).select(
        "id", pl.col("bin").cast(pl.String).alias("source")
    )


def _by_bin(binning: str, frame: pl.DataFrame) -> pl.DataFrame:
    """Turn a per-source table back into one keyed by binning and bin."""
    return frame.select(
        pl.lit(binning).alias("binning"),
        pl.col("source").cast(pl.Int64).alias("bin"),
        pl.exclude("source"),
    )


def write_landscape(folder: Path, tables: Landscape) -> list[Path]:
    """Write the two tables under ``folder``; return their paths."""
    paths = [folder / LANDSCAPE_SCORES, folder / LANDSCAPE_GOLD]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    tables.scores.write_parquet(paths[0])
    tables.gold.write_parquet(paths[1])
    return paths


def read_landscape(folder: Path) -> Landscape | None:
    """Read the tables of a photo folder, or ``None`` when it has none."""
    if not (folder / LANDSCAPE_SCORES).exists():
        return None
    return Landscape(
        pl.read_parquet(folder / LANDSCAPE_SCORES),
        pl.read_parquet(folder / LANDSCAPE_GOLD),
    )
