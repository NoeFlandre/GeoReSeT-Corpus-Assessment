"""The root card of the assessment dataset: a short guide, the scores, the folders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import front_matter, markdown_table
from georeset_corpus_assessment.publish import (
    KNN_MAP,
    MAP,
    POLYGON_MAP,
    variant_prefix,
)

if TYPE_CHECKING:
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


@dataclass(frozen=True)
class Variant:
    """One pool's run: what the root card reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    """

    landuse: str
    metrics: pl.DataFrame
    summary: Summary
    pool: int
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND
    polygon_map: bool = False


def render_comparison(yes: Variant, no: Variant, gemma: Variant | None = None) -> str:
    """Return the root README: the scores side by side, and where each pool lives."""
    pools = [yes, no, *([gemma] if gemma is not None else [])]
    configs = "".join(configs_for(pool) for pool in pools)
    revision = settings.SOURCE_DATASET_REVISION[:7]
    body = f"""
# GeoReSeT Corpus Assessment

How well does a language model name the habitat a sentence describes? Each sentence from the [GeoReSeT corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) is checked against the [EUNIS habitat map](https://zenodo.org/records/16985100). The model reads the sentence and names the habitat classes it thinks the place has. Its answer is scored against the map.

## Results

{results_table(pools)}

Micro F1 on {yes.summary.sentences:,} sentences per pool. Higher is better. The baseline always names the most common class of the sample.

## Folders

{folders_table(pools)}

Each folder has the model's answer for each sentence, the scores at every level, its maps and its own card.

## Maps

{maps_section(pools)}

## Method

- **Source:** [`{settings.SOURCE_DATASET}`](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) at revision `{revision}`.
- **Pools:** sentences that a labelling model marked as describing land use (`yes`) or not (`no`). The pools differ only in those labels.
- **Sample:** {yes.summary.sentences:,} sentences, spread over the map by H3 cell, with seed {settings.SEED}.
- **Truth:** the habitat classes that cover at least 10% of the place's polygon on the EUNIS map.
- **Model:** [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) at revision `{settings.MODEL_REVISION[:7]}`, bfloat16, prompt `zero-shot-v2`.

## Use

```python
from datasets import load_dataset

answers = load_dataset("{settings.RESULTS_DATASET}", "{_config_name(yes)}-predictions", split="train")
```

## Notes

- The truth comes from a modelled map, not from the sentence.
- Nearest-neighbour experiments are in `{variant_prefix("yes")}` only.
- Sentences come from OpenStreetMap and public web pages. Their licences are in the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}).
"""
    return front_matter(configs) + body


def results_table(pools: list[Variant]) -> str:
    """Return micro F1 at levels 1 and 3, with the baseline, for each pool."""
    rows = [
        [
            _pool_name(pool),
            *(
                f"{_value(_full_run(pool.metrics), column, level):.3f}"
                for column, level in _CELLS
            ),
        ]
        for pool in pools
    ]
    return markdown_table(
        ["Pool", "Level 1", "Level 3", "Baseline, level 1", "Baseline, level 3"], rows
    )


_CELLS = (
    ("micro_f1", 1),
    ("micro_f1", 3),
    ("baseline_micro_f1", 1),
    ("baseline_micro_f1", 3),
)


def maps_section(pools: list[Variant]) -> str:
    """Return each pool's maps: where its sample is, its places, its KNN regions."""
    return "\n\n".join(_pool_maps(pool) for pool in pools)


def _pool_maps(pool: Variant) -> str:
    folder = variant_prefix(pool.landuse, pool.labelling_round)
    name = _pool_name(pool)
    lines = [
        f"### {name}",
        "",
        f"![Where the sample of {name} is: sentences per H3 cell]({folder}{MAP})",
    ]
    if pool.polygon_map:
        lines.append(
            f"![The places (polygons) of the sample of {name}]({folder}{POLYGON_MAP})"
        )
    if pool.knn is not None:
        lines.append(f"![Neighbour and test regions of {name}]({folder}{KNN_MAP})")
    return "\n".join(lines)


def folders_table(pools: list[Variant]) -> str:
    """Return the folder of each pool, its size and the model that labelled it."""
    rows = []
    for pool in pools:
        prefix = variant_prefix(pool.landuse, pool.labelling_round)
        meaning = "describes land use" if pool.landuse == "yes" else "does not"
        rows.append(
            [
                f"[`{prefix}`]({prefix}README.md)",
                meaning,
                f"{pool.pool:,}",
                settings.LABELLER_NAMES[pool.labelling_round],
            ]
        )
    return markdown_table(["Folder", "Sentences", "In the pool", "Labelled by"], rows)


def configs_for(variant: Variant) -> str:
    """Return the dataset configs of one pool; the default LFM yes predictions lead.

    A pool with no nearest-neighbour experiments lists only its predictions and metrics.
    """
    folder = variant_prefix(variant.landuse, variant.labelling_round)
    name = _config_name(variant)
    return "".join(
        f"- config_name: {name}-{experiment}\n  data_files: {folder}{path}\n"
        f"{_default_flag(variant, experiment)}"
        for experiment, path in _config_files(variant)
    )


def _config_files(variant: Variant) -> list[tuple[str, str]]:
    """Return the (experiment, file) pairs that the pool has."""
    if variant.knn is None:
        return [item for item in CONFIG_FILES if item[0] in _LLM_EXPERIMENTS]
    return list(CONFIG_FILES)


def _default_flag(variant: Variant, experiment: str) -> str:
    """Return the default marker for the yes predictions of the default round."""
    is_default = variant.labelling_round == settings.DEFAULT_ROUND
    if is_default and variant.landuse == "yes" and experiment == "predictions":
        return "  default: true\n"
    return ""


def _config_name(variant: Variant) -> str:
    """Return the config prefix: the pool's folder name."""
    return variant_prefix(variant.landuse, variant.labelling_round).rstrip("/")


def _pool_name(pool: Variant) -> str:
    """Return the pool's name for the results table."""
    labeller = settings.LABELLER_NAMES[pool.labelling_round]
    if pool.landuse == "yes":
        return f"{labeller}, describes land use"
    return f"{labeller}, does not"


def _full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())


def _value(frame: pl.DataFrame, column: str, level: int) -> float:
    return float(frame.filter(pl.col("level") == level)[column][0])
