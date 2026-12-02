"""The comparison card: the same three experiments on the two land-use pools.

Each table cell gives the ``yes`` value, then the ``no`` value, so the two
pools can be read side by side. The root README of the results dataset is this card.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    RESULTS_HEADER,
    front_matter,
    markdown_table,
)
from georeset_corpus_assessment.legend import MAX_LEVEL
from georeset_corpus_assessment.places import ALL
from georeset_corpus_assessment.publish import variant_prefix

if TYPE_CHECKING:
    from georeset_corpus_assessment.card import KnnResults, PlaceResults
    from georeset_corpus_assessment.scoring import Summary

LEVELS_SHOWN = (1, MAX_LEVEL)
# The experiments a pool has without nearest neighbours: the model's predictions and scores.
_LLM_EXPERIMENTS = ("predictions", "metrics")
CONFIG_FILES = (
    ("predictions", "data/*.parquet"),
    ("metrics", "metrics.parquet"),
    ("knn-predictions", "knn/predictions.parquet"),
    ("knn-neighbours", "knn/neighbours.parquet"),
    ("knn-metrics", "knn/metrics.parquet"),
    ("places-predictions", "knn_places/predictions.parquet"),
    ("places-metrics", "knn_places/metrics.parquet"),
)


@dataclass(frozen=True)
class Variant:
    """One land-use pool's run: what the comparison reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    """

    landuse: str
    metrics: pl.DataFrame
    summary: Summary
    pool: int
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND


def render_comparison(yes: Variant, no: Variant, gemma: Variant | None = None) -> str:
    """Return the root README: the pools side by side and where each one lives.

    ``gemma`` is the yes pool of the second labelling round, when it has been run.
    """
    revision = settings.SOURCE_DATASET_REVISION[:7]
    body = f"""
# GeoReSeT Corpus Assessment: land use yes against no

Does the land-use labelling change what the downstream evaluation measures? The same three experiments run on two pools of the same corpus. They differ in one thing: which sentences are in the pool.

- **Yes**, in [`landuse-yes/`](landuse-yes/README.md): sentences the labelling round marked as describing land use.
- **No**, in [`landuse-no/`](landuse-no/README.md): sentences it marked as not describing land use.

Everything else is the same: source `{settings.SOURCE_DATASET}` at revision `{revision}`, the model and prompt, the sample of {yes.summary.sentences:,} sentences and its seed, the nearest-neighbour split and vote. Each cell below gives the **yes** value, then the **no** value.

## Pools

{pool_table(yes, no)}

## Experiment 1: a language model reads each sentence

{llm_table(yes, no)}

{knn_sections(yes, no)}

## Files

- `landuse-yes/` and `landuse-no/`: each pool's predictions, metrics, maps and card, with the column descriptions.
"""
    configs = configs_for(yes) + configs_for(no)
    if gemma is not None:
        body += labeller_section(yes, gemma)
        configs += configs_for(gemma)
    return front_matter(configs) + body


def labeller_section(lfm: Variant, gemma: Variant) -> str:
    """Return the section that compares the yes pools of the two labelling rounds."""
    folder = variant_prefix(gemma.landuse, gemma.labelling_round)
    return f"""
## Labelling rounds: the yes pool of each round

Each round picks its own yes pool, with the same rules, seed and sample size. Only the labelling round differs: LFM is `lfm25-dspark-p2fb4856` and Gemma is `gemma4-e4b-p2fb4856`. Each cell gives the **LFM** value, then the **Gemma** value. Gemma's failed rows are not in its pool.

{labeller_pool_table(lfm, gemma)}

{labeller_llm_table(lfm, gemma)}

The Gemma pool's full card and predictions are in [`{folder}`]({folder}README.md). It has the model experiment only.
"""


def configs_for(variant: Variant) -> str:
    """Return the dataset configs of one pool; the default LFM yes predictions lead.

    A pool with no nearest-neighbour experiments lists only its predictions and metrics.
    """
    folder = variant_prefix(variant.landuse, variant.labelling_round)
    name = _config_name(variant)
    is_default = variant.labelling_round == settings.DEFAULT_ROUND
    lines = []
    for experiment, path in CONFIG_FILES:
        if variant.knn is None and experiment not in _LLM_EXPERIMENTS:
            continue
        default = (
            "  default: true\n"
            if is_default and variant.landuse == "yes" and experiment == "predictions"
            else ""
        )
        lines.append(
            f"- config_name: {name}-{experiment}\n  data_files: {folder}{path}\n{default}"
        )
    return "".join(lines)


def _config_name(variant: Variant) -> str:
    """Return the config prefix: the pool's name, with the round when it isn't the default."""
    if variant.labelling_round == settings.DEFAULT_ROUND:
        return variant.landuse
    return f"{variant.landuse}-{variant.labelling_round}"


def labeller_pool_table(lfm: Variant, gemma: Variant) -> str:
    """Return the sizes of the two yes pools and of the sample."""
    rows = [
        ("Sentences in the pool", lambda v: f"{v.pool:,}"),
        ("Sentences in the sample", lambda v: f"{v.summary.sentences:,}"),
        ("True classes per sentence", lambda v: f"{v.summary.gold_per_sentence:.2f}"),
        (
            "Classes named per sentence",
            lambda v: f"{v.summary.predicted_per_sentence:.2f}",
        ),
        ("Baseline class", lambda v: f"`{v.summary.baseline_class}`"),
    ]
    return markdown_table(
        ["Measure", "LFM / Gemma"],
        [[name, f"{show(lfm)} / {show(gemma)}"] for name, show in rows],
    )


def labeller_llm_table(lfm: Variant, gemma: Variant) -> str:
    """Return the model's scores per level, LFM then Gemma, with the baseline."""
    full = [_full_run(lfm.metrics), _full_run(gemma.metrics)]
    rows = [
        [str(level), *(_pair(*full, column, level) for column in _LLM_COLUMNS)]
        for level in range(1, MAX_LEVEL + 1)
    ]
    return markdown_table(RESULTS_HEADER, rows)


def knn_sections(yes: Variant, no: Variant) -> str:
    """Return experiments 2 and 3, or a note when a pool lacks their results."""
    yes_knn, no_knn = yes.knn, no.knn
    yes_places, no_places = yes.places, no.places
    if yes_knn is None or no_knn is None or yes_places is None or no_places is None:
        return (
            "The no pool has only the model experiment (no nearest-neighbour results "
            "were published for it), so experiments 2 and 3 compare nothing and are "
            "left out."
        )
    return f"""## Experiment 2: nearest neighbours per sentence

{knn_table(yes_knn.metrics, no_knn.metrics)}

## Experiment 3: nearest neighbours per place

{knn_table(_all_places(yes), _all_places(no))}"""


def _knn_count(variant: Variant, key: str) -> str:
    """Return one nearest-neighbour count, or a dash when the pool has none."""
    if variant.knn is None:
        return "—"
    return f"{variant.knn.summary[key]:,}"


def _places_count(variant: Variant, key: str) -> str:
    """Return one nearest-neighbour place count, or a dash when the pool has none."""
    if variant.places is None:
        return "—"
    return f"{variant.places.summary[key]:,}"


def pool_table(yes: Variant, no: Variant) -> str:
    """Return the sizes of the two pools and of their experiment splits."""
    rows = [
        ("Sentences in the pool", lambda v: f"{v.pool:,}"),
        ("Sentences in the sample", lambda v: f"{v.summary.sentences:,}"),
        ("True classes per sentence", lambda v: f"{v.summary.gold_per_sentence:.2f}"),
        (
            "Classes named per sentence",
            lambda v: f"{v.summary.predicted_per_sentence:.2f}",
        ),
        ("Baseline class", lambda v: f"`{v.summary.baseline_class}`"),
        (
            "Test sentences, experiment 2",
            lambda v: _knn_count(v, "test_sentences"),
        ),
        (
            "Neighbour sentences, experiment 2",
            lambda v: _knn_count(v, "train_sentences"),
        ),
        ("Test places, experiment 3", lambda v: _places_count(v, "test_places")),
        (
            "Neighbour places, experiment 3",
            lambda v: _places_count(v, "train_places"),
        ),
    ]
    return markdown_table(
        ["Measure", "Yes / no"],
        [[name, f"{show(yes)} / {show(no)}"] for name, show in rows],
    )


def llm_table(yes: Variant, no: Variant) -> str:
    """Return the full run's scores per level, for the model and the baseline."""
    full = [_full_run(yes.metrics), _full_run(no.metrics)]
    rows = [
        [
            str(level),
            *(_pair(*full, column, level) for column in _LLM_COLUMNS),
        ]
        for level in range(1, MAX_LEVEL + 1)
    ]
    return markdown_table(RESULTS_HEADER, rows)


_LLM_COLUMNS = ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1")


def knn_table(yes: pl.DataFrame, no: pl.DataFrame) -> str:
    """Return one row per k, and one for the baseline, micro then macro F1 per level."""
    header = ["k", "Micro F1 L1", "Micro F1 L3", "Macro F1 L1", "Macro F1 L3"]
    ks = sorted(set(yes["k"].to_list()))
    rows = [[str(k), *_scores(yes, no, "", k=k)] for k in ks]
    rows.append(_baseline_row(yes, no, ks[0]))
    return markdown_table(header, rows)


def _baseline_row(yes: pl.DataFrame, no: pl.DataFrame, k: int) -> list[str]:
    names = [_baseline_name(frame, k) for frame in (yes, no)]
    return [f"Baseline: {names[0]} / {names[1]}", *_scores(yes, no, "baseline_", k=k)]


def _scores(yes: pl.DataFrame, no: pl.DataFrame, prefix: str, **keys: int) -> list[str]:
    """Return micro then macro F1 at levels 1 and 3, as yes / no pairs."""
    return [
        _pair(yes, no, f"{prefix}{column}", level, **keys)
        for column in ("micro_f1", "macro_f1")
        for level in LEVELS_SHOWN
    ]


def _all_places(variant: Variant) -> pl.DataFrame:
    if variant.places is None:
        msg = "this pool has no nearest-neighbour places experiment"
        raise ValueError(msg)
    return variant.places.metrics.filter(pl.col("bucket") == ALL)


def _full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())


def _baseline_name(frame: pl.DataFrame, k: int) -> str:
    return f"`{frame.filter(pl.col('k') == k)['baseline'][0]}`"


def _pair(
    yes: pl.DataFrame, no: pl.DataFrame, column: str, level: int, **keys: int
) -> str:
    yes_value = _value(yes, column, level, **keys)
    no_value = _value(no, column, level, **keys)
    return f"{yes_value:.3f} / {no_value:.3f}"


def _value(frame: pl.DataFrame, column: str, level: int, **keys: int) -> float:
    rows = frame.filter(pl.col("level") == level)
    for name, value in keys.items():
        rows = rows.filter(pl.col(name) == value)
    return float(rows[column][0])
