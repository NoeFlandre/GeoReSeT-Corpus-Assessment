"""Render the dataset card of the results dataset from the scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.legend import MAX_LEVEL

if TYPE_CHECKING:
    import polars as pl

    from georeset_corpus_assessment.scoring import Summary

HEADER = """---
license: other
pretty_name: GeoReSeT Corpus Assessment
task_categories:
- text-classification
language:
- en
tags:
- eunis
- habitat
- land-cover
- openstreetmap
- llm-evaluation
configs:
- config_name: predictions
  data_files: data/*.parquet
  default: true
- config_name: metrics
  data_files: metrics.parquet
---
"""

TABLE_HEAD = (
    "| Level | Model micro F1 | Model macro F1 | Baseline micro F1 "
    "| Baseline macro F1 |\n|---|---|---|---|---|"
)


def _short(revision: str) -> str:
    return revision[:7]


def results_table(metrics: pl.DataFrame, prefix: int) -> str:
    """Return the Markdown table of one prefix, one row per level."""
    rows = metrics.filter(metrics["prefix"] == prefix).sort("level")
    lines = [TABLE_HEAD]
    lines.extend(
        f"| {row['level']} | {row['micro_f1']:.3f} | {row['macro_f1']:.3f} "
        f"| {row['baseline_micro_f1']:.3f} | {row['baseline_macro_f1']:.3f} |"
        for row in rows.iter_rows(named=True)
    )
    return "\n".join(lines)


def results_section(metrics: pl.DataFrame) -> str:
    """Return the table of the full run, then one line per smaller sample."""
    prefixes = sorted(set(metrics["prefix"].to_list()))
    largest = prefixes[-1]
    lines = [results_table(metrics, largest), ""]
    lines.extend(
        f"- First {prefix:,} sentences: micro F1 {_level3(metrics, prefix):.3f} at level 3."
        for prefix in prefixes[:-1]
    )
    return "\n".join(lines).rstrip()


def _level3(metrics: pl.DataFrame, prefix: int) -> float:
    rows = metrics.filter(
        (metrics["prefix"] == prefix) & (metrics["level"] == MAX_LEVEL)
    )
    return float(rows["micro_f1"][0])


def render(metrics: pl.DataFrame, summary: Summary) -> str:
    """Return the full README of the results dataset."""
    truncated = 100 * summary.truncated / summary.sentences
    body = f"""
# GeoReSeT Corpus Assessment

Can a small language model tell which habitat a place is, from one sentence about it?

We gave [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) {summary.sentences:,} English sentences that describe places on OpenStreetMap. For each one, it picked habitat classes from the EUNIS list. We compare its answers with the EUNIS habitat map of the same place.

![Where the sentences come from](assets/worldmap.png)

## Results

F1 goes from 0 (always wrong) to 1 (always right). Level 1 has the broadest classes and level 3 the most detailed. The baseline always answers `{summary.baseline_class}`, the most common class (in {summary.baseline_share:.0%} of the sentences).

{results_section(metrics)}
- The model names {summary.predicted_per_sentence:.2f} classes per sentence on average; the map gives {summary.gold_per_sentence:.2f}.
- {truncated:.0f}% of answers were too long (over {settings.MAX_NEW_TOKENS:,} tokens) and count as empty.

## How it was made

- **Sentences:** from [{settings.SOURCE_DATASET}](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) (revision `{_short(settings.SOURCE_DATASET_REVISION)}`): written in English, about land use, and tied to one place with a habitat label. They are spread evenly over the map: one sentence per area in turn, with seed {settings.SEED}.
- **True classes:** the EUNIS classes that cover at least 10% of the place.
- **Model:** revision `{_short(settings.MODEL_REVISION)}`, run with `{settings.ENGINE}`, no examples in the prompt, deterministic answers.

## Files

- `data/`: one row per sentence, with the text, the true and predicted classes, and the full model answer.
- `metrics.parquet`: the scores above.
- `assets/worldmap.png`: the map above, with one hexagon per sampling area (H3 resolution 5).

Source texts keep their original licences (ODbL, CC-BY-SA 4.0 and others).
"""
    return HEADER + body
