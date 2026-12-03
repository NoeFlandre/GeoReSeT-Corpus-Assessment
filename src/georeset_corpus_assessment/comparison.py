"""The root card of the assessment dataset: a short guide, the scores, the folders.

Every published pool has a section: EUNIS and WorldCover, on corpus sentences and on
photo captions. Each pool shows its scores, its folder and its maps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    LEGEND_RECORD,
    WORLDCOVER_RECORD,
    front_matter,
    markdown_table,
)
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.publish import (
    KNN_MAP,
    MAP,
    POLYGON_MAP,
    variant_prefix,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from georeset_corpus_assessment.card import KnnResults, PlaceResults
    from georeset_corpus_assessment.scoring import Summary

CONFIG_FILES = (
    ("predictions", "predictions.parquet"),
    ("metrics", "metrics.parquet"),
    ("knn-predictions", "knn/predictions.parquet"),
    ("knn-neighbours", "knn/neighbours.parquet"),
    ("knn-metrics", "knn/metrics.parquet"),
    ("places-predictions", "knn_places/predictions.parquet"),
    ("places-metrics", "knn_places/metrics.parquet"),
)
# Experiments a pool has without nearest neighbours: the model's predictions and scores.
_LLM_EXPERIMENTS = ("predictions", "metrics")
# The evals, in card order: (task, unit, heading).
EVALS = (
    ("eunis", "sentence", "EUNIS habitats, corpus sentences"),
    ("eunis", "photo", "EUNIS habitats, photo captions"),
    ("worldcover", "sentence", "WorldCover land cover, corpus sentences"),
    ("worldcover", "photo", "WorldCover land cover, photo captions"),
)
_EUNIS_CELLS = (
    ("Level 1", "micro_f1", 1),
    ("Level 3", "micro_f1", 3),
    ("Baseline, level 1", "baseline_micro_f1", 1),
    ("Baseline, level 3", "baseline_micro_f1", 3),
)
_WORLDCOVER_CELLS = (
    ("Micro F1", "micro_f1", 1),
    ("Macro F1", "macro_f1", 1),
    ("Baseline, micro F1", "baseline_micro_f1", 1),
)


@dataclass(frozen=True)
class Variant:
    """One pool's run: what the root card reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    ``folder`` is the pool's folder on the Hub; empty means the land-use pool's.
    """

    landuse: str
    metrics: pl.DataFrame
    summary: Summary
    pool: int
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND
    polygon_map: bool = False
    folder: str = ""
    task: str = "eunis"
    unit: str = "sentence"
    captioner: str = ""

    @property
    def prefix(self) -> str:
        """Return the pool's folder, ending with a slash."""
        return self.folder or variant_prefix(self.landuse, self.labelling_round)


def render_comparison(
    pools: list[Variant],
    pending: Sequence[str] = (),
    quality: str = "",
) -> str:
    """Return the root README: every eval's scores, folders and maps.

    ``pending`` lists the runs not published yet, one line each; none hides the
    section. ``quality`` is the text quality section, or nothing when it is not run.
    """
    configs = "".join(configs_for(pool) for pool in pools)
    revision = settings.SOURCE_DATASET_REVISION[:7]
    body = f"""
# GeoReSeT Corpus Assessment

How well does a language model name the land a text describes? Each text is a sentence from the [GeoReSeT corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) or a caption of a geotagged photo from [{settings.PHOTO_DATASET}](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). The model reads the text and names the classes it thinks the place has. Its answer is scored against a map: the [EUNIS habitat map]({LEGEND_RECORD}) for Europe, or [ESA WorldCover 2021]({WORLDCOVER_RECORD}) for the whole world.

## Results

{results_section(pools)}
{knn_section(pools)}{quality}{pending_section(pending)}
## Folders

{folders_table(pools)}

Each folder has the model's answer for each text, the scores, its maps and its own card.

## Maps

Where each sample was drawn from: the texts per H3 cell, the places (polygons) the sentences are about, and, for the nearest-neighbour experiments, the neighbour and test regions.

{maps_section(pools)}

## Method

- **Source:** [`{settings.SOURCE_DATASET}`](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) at revision `{revision}`, and the photo captions of [`{settings.PHOTO_DATASET}`](https://huggingface.co/datasets/{settings.PHOTO_DATASET}).
- **Pools:** sentences that a labelling model marked as describing land use (`yes`) or not (`no`), or photos captioned by a vision model.
- **Sample:** {settings.LIMIT:,} texts per pool, spread over the map by H3 cell, with seed {settings.SEED}.
- **Truth, EUNIS:** the habitat classes that cover at least 10% of the place's polygon, or the class of the pixel under a photo.
- **Truth, WorldCover:** the same rules on the WorldCover map, worldwide.
- **Model:** [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) at revision `{settings.MODEL_REVISION[:7]}`, bfloat16.

## Use

```python
from datasets import load_dataset

answers = load_dataset("{settings.RESULTS_DATASET}", "{_config_name(pools[0])}-predictions", split="train")
```

## Notes

- The truth comes from a modelled map, not from the text.
- Sentences come from OpenStreetMap and public web pages. Their licences are in the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}).
"""
    return front_matter(configs) + body


def results_section(pools: list[Variant]) -> str:
    """Return one table per eval that has pools, under its heading."""
    groups = [(heading, _members(pools, task, unit)) for task, unit, heading in EVALS]
    return "\n\n".join(
        f"### {heading}\n\n{results_table(members)}"
        for heading, members in groups
        if members
    )


def knn_section(pools: list[Variant]) -> str:
    """Return the nearest-neighbour scores of the pools that have them, or nothing.

    Each row takes the k with the best per-sentence micro F1 at level 1.
    """
    rows = [
        _knn_row(pool, pool.knn, pool.places)
        for pool in pools
        if pool.knn is not None and pool.places is not None
    ]
    if not rows:
        return ""
    table = markdown_table(
        [
            "Eval",
            "Pool",
            "k",
            "Per sentence",
            "Per place",
            "Baseline, per sentence",
        ],
        rows,
    )
    return f"""
## Nearest neighbours

No language model: a test text takes the classes of its k most similar texts from other regions, by the corpus's own sentence embeddings. Per place pools every sentence about one polygon. Micro F1 at level 1; the details are in each folder's card.

{table}
"""


def _knn_row(pool: Variant, knn: KnnResults, places: PlaceResults) -> list[str]:
    sentences = knn.metrics.filter(pl.col("level") == 1)
    best = sentences.sort(["micro_f1", "k"], descending=[True, False]).row(
        0, named=True
    )
    per_place = places.metrics.filter(
        (pl.col("level") == 1)
        & (pl.col("bucket") == "all")
        & (pl.col("k") == best["k"])
    )
    return [
        _heading(pool),
        _pool_name(pool),
        str(best["k"]),
        f"{best['micro_f1']:.3f}",
        f"{per_place['micro_f1'][0]:.3f}",
        f"{best['baseline_micro_f1']:.3f}",
    ]


_QUALITY_PENDING = "- **Text quality audit:**"


def splice_quality(readme: str, section: str) -> str:
    """Return a published root card with ``section`` placed before its folders.

    An earlier copy of the section is replaced, and the pending line for the
    audit is dropped. Every other section of the card is kept as it is.
    """
    if "\n## Folders\n" not in readme:
        message = "the card has no Folders section to splice before"
        raise ValueError(message)
    kept = "".join(
        line
        for line in readme.splitlines(keepends=True)
        if not line.startswith(_QUALITY_PENDING)
    )
    without_old = re.sub(
        r"## Text quality\n.*?(?=^## )", "", kept, flags=re.DOTALL | re.MULTILINE
    )
    return without_old.replace("## Folders\n", f"{section}## Folders\n", 1)


def pending_section(pending: Sequence[str]) -> str:
    """Return the runs still to come, one bullet each, or nothing."""
    if not pending:
        return ""
    items = "\n".join(f"- {line}" for line in pending)
    return f"\n## Pending\n\n{items}\n"


def _members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    return [pool for pool in pools if pool.task == task and pool.unit == unit]


def results_table(pools: list[Variant]) -> str:
    """Return the micro F1 and baseline of each pool of one eval."""
    cells = _WORLDCOVER_CELLS if pools[0].task == "worldcover" else _EUNIS_CELLS
    rows = [
        [
            _pool_name(pool),
            *(
                f"{_value(_full_run(pool.metrics), column, level):.3f}"
                for _, column, level in cells
            ),
        ]
        for pool in pools
    ]
    return markdown_table(["Pool", *(name for name, _, _ in cells)], rows)


def folders_table(pools: list[Variant]) -> str:
    """Return the folder of each pool, its eval, its size and who made its texts."""
    rows = [
        [
            f"[`{pool.prefix}`]({pool.prefix}README.md)",
            _heading(pool),
            _meaning(pool),
            f"{pool.pool:,}",
            _maker(pool),
        ]
        for pool in pools
    ]
    return markdown_table(
        ["Folder", "Eval", "Texts", "In the pool", "Labelled or captioned by"], rows
    )


def maps_section(pools: list[Variant]) -> str:
    """Return each pool's maps: where its sample is, its places, its KNN regions."""
    return "\n\n".join(_pool_maps(pool) for pool in pools)


def _pool_maps(pool: Variant) -> str:
    name = f"{_heading(pool)}: {_pool_name(pool)}"
    lines = [
        f"### {name}",
        "",
        f"![Where the sample is: texts per H3 cell]({pool.prefix}{MAP})",
    ]
    if pool.polygon_map:
        lines.append(
            f"![The places (polygons) of the sample]({pool.prefix}{POLYGON_MAP})"
        )
    if pool.knn is not None:
        lines.append(f"![Neighbour and test regions]({pool.prefix}{KNN_MAP})")
    return "\n".join(lines)


def configs_for(variant: Variant) -> str:
    """Return the dataset configs of one pool; the first pool's predictions lead.

    A pool with no nearest-neighbour experiments lists only its predictions and metrics.
    """
    name = _config_name(variant)
    return "".join(
        f"- config_name: {name}-{experiment}\n  data_files: {variant.prefix}{path}\n"
        f"{_default_flag(variant, experiment)}"
        for experiment, path in _config_files(variant)
    )


def _config_files(variant: Variant) -> list[tuple[str, str]]:
    """Return the (experiment, file) pairs that the pool has."""
    if variant.knn is None:
        return [item for item in CONFIG_FILES if item[0] in _LLM_EXPERIMENTS]
    return list(CONFIG_FILES)


def _default_flag(variant: Variant, experiment: str) -> str:
    """Return the default marker for the EUNIS yes predictions of the default round."""
    is_default = (
        variant.labelling_round == settings.DEFAULT_ROUND
        and not variant.folder
        and variant.landuse == "yes"
    )
    if is_default and experiment == "predictions":
        return "  default: true\n"
    return ""


def _config_name(variant: Variant) -> str:
    """Return the config prefix: the pool's folder name."""
    return variant.prefix.rstrip("/")


def _heading(pool: Variant) -> str:
    return next(h for t, u, h in EVALS if t == pool.task and u == pool.unit)


def _meaning(pool: Variant) -> str:
    if pool.unit == "photo":
        return "photo captions"
    return "describes land use" if pool.landuse == "yes" else "does not"


def _maker(pool: Variant) -> str:
    if pool.unit == "photo":
        return CAPTIONERS[pool.captioner][0]
    return settings.LABELLER_NAMES[pool.labelling_round]


def _pool_name(pool: Variant) -> str:
    """Return the pool's name for the tables and maps."""
    if pool.unit == "photo":
        return f"{_maker(pool)} captions"
    return f"{_maker(pool)}, {_meaning(pool)}"


def _full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())


def _value(frame: pl.DataFrame, column: str, level: int) -> float:
    return float(frame.filter(pl.col("level") == level)[column][0])
