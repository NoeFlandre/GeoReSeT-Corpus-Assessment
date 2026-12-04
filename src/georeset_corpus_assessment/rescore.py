"""Add the 95% bootstrap intervals to the scores of a pool already published.

Pools published before the intervals have score tables with bare F1 values. This
module scores them again from their own predictions, with no new model run: the
language model's ``metrics.parquet`` (and ``languages.parquet`` for translated
runs), the nearest neighbours' ``knn/`` and ``knn_places/`` tables. The point
scores must come out exactly as published, or the pool is refused. The card's
score tables are then rendered again in place, and a line under its baseline
explains the intervals; the rest of the card is kept.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.card import (
    INTERVAL_NOTE,
    LANGUAGES,
    knn_table,
    language_table,
    place_breakdown,
    results_table,
)
from georeset_corpus_assessment.knn import score_knn, score_languages
from georeset_corpus_assessment.places import ALL, score_places
from georeset_corpus_assessment.publish import KNN_DIR, PLACES_DIR, PREDICTIONS
from georeset_corpus_assessment.scoring import (
    F1_COLUMNS,
    INTERVALS,
    language_scores,
    most_frequent_gold,
    score_prefixes,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend

METRICS = "metrics.parquet"
README = "README.md"
# Rows are matched on these columns when the scores are compared.
_KEYS = ("prefix", "k", "bucket", "language", "level")
_TOLERANCE = 1e-9
# The card's baseline bullet; the intervals are explained right under it.
_BASELINE = re.compile(r"^- \*\*Baseline:\*\*.*$", re.MULTILINE)


class Answers:
    """The published answers of one pool folder, read once."""

    def __init__(self, folder: Path) -> None:
        """Read the model's answers, and the neighbours' when the folder has them."""
        self.model = pl.read_parquet(folder / PREDICTIONS).sort("position")
        self.knn = _read(folder / KNN_DIR / PREDICTIONS)
        self.places = _read(folder / PLACES_DIR / PREDICTIONS)


def folders_to_rescore(snapshot: Path) -> list[Path]:
    """Return the pool folders of a snapshot with a score table without intervals."""
    folders = sorted(path.parent for path in snapshot.rglob("summary.json"))
    return [
        folder
        for folder in folders
        if (folder / PREDICTIONS).exists() and not _has_intervals(folder)
    ]


def rescore(folder: Path, legend: Legend) -> list[Path]:
    """Score a pool folder again with intervals; return the files it rewrote.

    Raises ``ValueError``, before writing anything, when a point score differs
    from the published one. The card is rewritten only when every score table in
    it is found as published.
    """
    tables = _rescored(folder, legend)
    for name, _, new in tables:
        new.write_parquet(folder / name)
    written = [folder / name for name, _, _ in tables]
    if _rewrite_card(folder / README, tables, legend):
        written.append(folder / README)
    return written


def _has_intervals(folder: Path) -> bool:
    return all(
        INTERVALS[0] in pl.read_parquet_schema(folder / name)
        for name in _RESCORERS
        if (folder / name).exists()
    )


def _rescored(
    folder: Path, legend: Legend
) -> list[tuple[str, pl.DataFrame, pl.DataFrame]]:
    """Return each score table of the folder: its name, published and new."""
    answers = Answers(folder)
    tables = []
    for name, rescorer in _RESCORERS.items():
        if (folder / name).exists():
            old = pl.read_parquet(folder / name)
            new = rescorer(answers, old, legend)
            _check_same(old, new, folder / name)
            tables.append((name, old, new))
    return tables


def _read(path: Path) -> pl.DataFrame | None:
    return pl.read_parquet(path) if path.exists() else None


def _metrics(answers: Answers, old: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    prefixes = tuple(sorted(set(old["prefix"].to_list())))
    return score_prefixes(answers.model, legend, prefixes)


def _languages(answers: Answers, old: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    baseline, _ = most_frequent_gold(answers.model)
    return language_scores(answers.model, legend, _language_order(old), baseline)


def _knn(answers: Answers, _old: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    return score_knn(_required(answers.knn, KNN_DIR), legend)


def _knn_languages(answers: Answers, old: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    return score_languages(
        _required(answers.knn, KNN_DIR), answers.model, legend, _language_order(old)
    )


def _places(answers: Answers, _old: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    return score_places(_required(answers.places, PLACES_DIR), legend)


_RESCORERS: dict[str, Callable[[Answers, pl.DataFrame, Legend], pl.DataFrame]] = {
    METRICS: _metrics,
    LANGUAGES: _languages,
    f"{KNN_DIR}/{METRICS}": _knn,
    f"{KNN_DIR}/{LANGUAGES}": _knn_languages,
    f"{PLACES_DIR}/{METRICS}": _places,
}


def _required(answers: pl.DataFrame | None, folder: str) -> pl.DataFrame:
    if answers is None:
        message = f"{folder}/ has scores but no {PREDICTIONS}"
        raise ValueError(message)
    return answers


def _language_order(old: pl.DataFrame) -> list[str]:
    """Return the languages of a published table, in its order."""
    return old["language"].unique(maintain_order=True).to_list()


def _check_same(old: pl.DataFrame, new: pl.DataFrame, path: Path) -> None:
    """Raise unless ``new`` has the rows and point scores of ``old``."""
    largest = _largest_gap(old, new)
    if largest is None or largest > _TOLERANCE:
        message = f"{path.name}: the scores differ from the published ones ({path})"
        raise ValueError(message)


def _largest_gap(old: pl.DataFrame, new: pl.DataFrame) -> float | None:
    """Return the largest gap between the two tables' scores; None if rows differ."""
    keys = [key for key in _KEYS if key in old.columns]
    compared = ["sentences", *F1_COLUMNS]
    joined = old.select(*keys, *compared).join(
        new.select(*keys, *compared), on=keys, how="full", suffix="_new"
    )
    if not joined.height == old.height == new.height:
        return None
    return joined.select(
        pl.max_horizontal(
            (pl.col(column) - pl.col(f"{column}_new")).abs().max()
            for column in compared
        )
    ).item()


def _rewrite_card(
    card: Path, tables: list[tuple[str, pl.DataFrame, pl.DataFrame]], legend: Legend
) -> bool:
    """Swap each score table of the card for its new render; False if any is missing."""
    text = card.read_text(encoding="utf-8") if card.exists() else ""
    swaps = _swaps(tables, legend, text)
    if not all(before in text for before in swaps):
        return False
    for before, after in swaps.items():
        text = text.replace(before, after)
    card.write_text(_with_interval_note(text), encoding="utf-8")
    return True


def _swaps(
    tables: list[tuple[str, pl.DataFrame, pl.DataFrame]], legend: Legend, text: str
) -> dict[str, str]:
    """Return each table the card shows, as published, mapped to its new render.

    A table belongs to a section of the card; tables of sections the card does
    not have, such as the neighbours' on a WorldCover card, are left out.
    """
    return {
        render(old, legend): render(new, legend)
        for name, old, new in tables
        for section, renders in [_CARD_TABLES[name]]
        if section in text
        for render in renders
    }


def _with_interval_note(text: str) -> str:
    """Return the card with the intervals explained under its baseline, once."""
    if INTERVAL_NOTE in text:
        return text
    return _BASELINE.sub(lambda found: f"{found.group(0)}\n{INTERVAL_NOTE}", text, 1)


def _results(metrics: pl.DataFrame, legend: Legend) -> str:
    # Each card shows the levels of its map: three for EUNIS, one for WorldCover.
    shown = metrics.filter(pl.col("level").is_in(legend.levels))
    return results_table(shown, max(metrics["prefix"].to_list()))


def _language_levels(scores: pl.DataFrame, legend: Legend) -> str:
    # The EUNIS card shows every level, the WorldCover card level 1 only.
    levels = (1, 2, 3) if len(legend.levels) > 1 else (1,)
    return language_table(scores, levels)


def _places_overall(metrics: pl.DataFrame, _legend: Legend) -> str:
    return knn_table(metrics.filter(pl.col("bucket") == ALL).drop("bucket"))


def _places_by_size(metrics: pl.DataFrame, _legend: Legend) -> str:
    return place_breakdown(metrics)


def _knn_scores(metrics: pl.DataFrame, _legend: Legend) -> str:
    return knn_table(metrics)


# The card section and the tables drawn from each score file. Neighbour language
# tables are not on the pool card.
_CARD_TABLES: dict[
    str, tuple[str, tuple[Callable[[pl.DataFrame, Legend], str], ...]]
] = {
    METRICS: ("", (_results,)),
    LANGUAGES: ("### By source language", (_language_levels,)),
    f"{KNN_DIR}/{METRICS}": ("## Experiment 2", (_knn_scores,)),
    f"{KNN_DIR}/{LANGUAGES}": ("", ()),
    f"{PLACES_DIR}/{METRICS}": ("## Experiment 3", (_places_overall, _places_by_size)),
}
