"""Refresh the live root card from the pool folders already on the Hub.

``publish-comparison`` writes the card from local run roots. Once the runs are
published, this module rebuilds it from the Hub alone: it reads each pool's small
files (summary, metrics, nearest-neighbour scores, per-source and gold tables),
re-renders the card, and keeps what other runs spliced in, such as the text quality
section, untouched. The image at the top of the card is committed with it.
"""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import BY_SOURCE, GOLD_LABELS, read_breakdown
from georeset_corpus_assessment.card import KnnResults, PlaceResults
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.hub import with_backoff
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    PLACES_DIR,
    POLYGON_MAP,
    SUMMARY,
    comparison_operations,
)
from georeset_corpus_assessment.scoring import Summary

if TYPE_CHECKING:
    from collections.abc import Sequence

# The pools of the root card, in the order it lists them.
ROOT_POOLS = (
    "eunis/sentences/yes/lfm",
    "eunis/sentences/no/lfm",
    "eunis/sentences/yes/gemma",
    "eunis/sentences/no/gemma",
    "eunis/photos/gemma",
    "eunis/photos/lfm",
    "worldcover/sentences/yes/lfm",
    "worldcover/sentences/no/lfm",
    "worldcover/sentences/yes/gemma",
    "worldcover/sentences/no/gemma",
    "worldcover/photos/gemma",
    "worldcover/photos/lfm",
    "eunis/sentences/translated/lfm",
    "eunis/sentences/translated/gemma",
    "eunis/sentences/matched/lfm",
    "eunis/sentences/matched/gemma",
    "worldcover/sentences/translated/lfm",
    "worldcover/sentences/translated/gemma",
    "worldcover/sentences/matched/lfm",
    "worldcover/sentences/matched/gemma",
)
METRICS = "metrics.parquet"
REGIONS = "regions.parquet"
# The only files a refresh reads: no predictions are downloaded.
SMALL_FILES = [
    "README.md",
    f"*/{SUMMARY}",
    f"*/{METRICS}",
    f"*/{KNN_DIR}/{METRICS}",
    f"*/{KNN_DIR}/{REGIONS}",
    f"*/{PLACES_DIR}/{METRICS}",
    f"*/{POLYGON_MAP}",
    f"*/{BY_SOURCE}",
    f"*/{GOLD_LABELS}",
]
_SECTION = re.compile(r"^## ([^\n]+)\n.*?(?=^## |\Z)", re.DOTALL | re.MULTILINE)
_CONFIG = re.compile(r"^- config_name: (\S+)\n(?:  .*\n)*", re.MULTILINE)
_CONFIGS = "configs:\n"
_DATA_FILES = re.compile(r"^  data_files: (\S+)$", re.MULTILINE)


def hub_variant(folder: Path, name: str | None = None) -> Variant:
    """Return the pool whose files the Hub keeps in ``folder``."""
    record = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))
    knn, places = folder / KNN_DIR, folder / PLACES_DIR
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(folder / METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=KnnResults(
            pl.read_parquet(knn / METRICS), {}, pl.read_parquet(knn / REGIONS)
        )
        if (knn / METRICS).exists()
        else None,
        places=PlaceResults(pl.read_parquet(places / METRICS), {})
        if (places / METRICS).exists()
        else None,
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        polygon_map=(folder / POLYGON_MAP).exists(),
        folder=f"{name or folder.name}/",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
        breakdown=read_breakdown(folder),
    )


def refresh_card(
    live: str, pools: list[Variant], pending: Sequence[str], files: Sequence[str]
) -> str:
    """Return the root card re-rendered from ``pools``, keeping what others added.

    Sections this package does not write are carried over from the ``live`` card. So are
    dataset configs it does not list, unless their data files are gone from the repo.
    """
    owned = _names(_SECTION, render_comparison(pools, ["-"]))
    card = render_comparison(pools, pending, _others(_SECTION, live, owned))
    kept = [
        block
        for block in _others(_CONFIG, live, _names(_CONFIG, card))
        if not _stale(block, files)
    ]
    return card.replace(_CONFIGS, _CONFIGS + "".join(kept), 1)


def _stale(block: str, files: Sequence[str]) -> bool:
    """Whether a config block points at data files that the repo does not hold."""
    match = _DATA_FILES.search(block)
    return match is not None and not any(
        fnmatch.fnmatch(path, match[1]) for path in files
    )


def _names(pattern: re.Pattern[str], text: str) -> set[str]:
    """Return the names (first group) of every block of ``text`` that matches."""
    return {match[1] for match in pattern.finditer(text)}


def _others(pattern: re.Pattern[str], text: str, known: set[str]) -> list[str]:
    """Return the blocks of ``text`` whose names are not in ``known``."""
    return [match[0] for match in pattern.finditer(text) if match[1] not in known]


def card_operations(card: str) -> list[CommitOperationAdd]:
    """Return the card commit: the README and the hero image it shows, in one commit."""
    hero = Path(__file__).parent / "assets" / "pipeline.png"
    return [
        CommitOperationAdd("README.md", card.encode("utf-8")),
        CommitOperationAdd("assets/pipeline.png", str(hero)),
    ]


def publish_root_card(pending: Sequence[str]) -> str:  # pragma: no cover
    """Refresh the live root card in one commit, refused if the card moved meanwhile."""
    api = HfApi()
    head = with_backoff(
        lambda: api.repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha
    )
    root = Path(
        with_backoff(
            lambda: snapshot_download(
                settings.RESULTS_DATASET,
                repo_type="dataset",
                revision=head,
                allow_patterns=SMALL_FILES,
            )
        )
    )
    pools = [
        hub_variant(root / name, name) for name in ROOT_POOLS if (root / name).is_dir()
    ]
    files = with_backoff(
        lambda: api.list_repo_files(
            settings.RESULTS_DATASET, repo_type="dataset", revision=head
        )
    )
    card = refresh_card(
        (root / "README.md").read_text(encoding="utf-8"), pools, pending, files
    )
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=comparison_operations(card),
        commit_message="Refresh the root card from the published pools",
        parent_commit=head,
    )
    return info.oid
