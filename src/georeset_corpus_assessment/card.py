"""Render the dataset card of the results dataset from the scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.legend import MAX_LEVEL
from georeset_corpus_assessment.prompt import build_messages, candidates

if TYPE_CHECKING:
    import polars as pl

    from georeset_corpus_assessment.legend import EunisClass, Legend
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

LEGEND_RECORD = settings.LEGEND_URL.split("/files/")[0]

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


def results_section(metrics: pl.DataFrame, summary: Summary) -> str:
    """Return the table of the full run, the takeaway, and where smaller samples are."""
    prefixes = sorted(set(metrics["prefix"].to_list()))
    smaller = " and ".join(f"{prefix:,}" for prefix in prefixes[:-1])
    lines = [
        results_table(metrics, prefixes[-1]),
        "",
        f"**In short:** {takeaway(metrics, summary)}",
    ]
    if smaller:
        lines += [
            "",
            f"Scores on the first {smaller} sentences are in `metrics.parquet`.",
        ]
    return "\n".join(lines)


def takeaway(metrics: pl.DataFrame, summary: Summary) -> str:
    """Return the plain-words summary of the full run against the baseline."""
    rows = metrics.filter(metrics["prefix"] == metrics["prefix"].max()).sort("level")
    micro, macro = _wins(rows, "micro_f1"), _wins(rows, "macro_f1")
    amount = (
        "more"
        if summary.predicted_per_sentence > summary.gold_per_sentence
        else "fewer"
    )
    return (
        f"the model names {amount} classes than the map shows "
        f"({summary.predicted_per_sentence:.2f} against {summary.gold_per_sentence:.2f} per sentence). "
        f"It beats the one-word baseline on micro F1 {_levels(micro)} and on macro F1 {_levels(macro)}. "
        "Macro F1 favours the model because the baseline never names a rare class."
    )


def _wins(rows: pl.DataFrame, column: str) -> list[int]:
    return rows.filter(rows[column] > rows[f"baseline_{column}"])["level"].to_list()


def _levels(levels: list[int]) -> str:
    if not levels:
        return "at no level"
    if len(levels) == MAX_LEVEL:
        return "at every level"
    return "at level " + " and ".join(str(level) for level in levels) + " only"


def prompt_example(legend: Legend) -> str:
    """Return the prompt as sent, with the class list shortened for reading."""
    system, user = build_messages("<sentence>", legend)
    lines = user["content"].splitlines()
    classes = [line for line in lines if line.startswith("- ")]
    shown = [*classes[:6], f"... ({len(classes)} classes in total, one per line)"]
    shown.append(classes[-1])
    head = lines[: lines.index(classes[0])]
    tail = lines[lines.index(classes[-1]) + 1 :]
    return "\n".join(
        [
            "[system]",
            system["content"],
            "",
            "[user]",
            *head,
            *shown,
            *tail,
        ]
    )


def level_counts(legend: Legend) -> dict[int, int]:
    """Return how many classes the legend has at each level."""
    return {
        level: len({c.path[level - 1] for c in legend if c.depth >= level})
        for level in range(1, MAX_LEVEL + 1)
    }


COLUMNS = {
    "id": "Sentence id in the source corpus",
    "text": "The sentence given to the model",
    "region": "Region of the source corpus",
    "polygon_id": "OpenStreetMap polygon the sentence describes",
    "cell": "H3 cell (resolution 5) used for sampling",
    "lat": "Latitude of the place",
    "lon": "Longitude of the place",
    "round": "Sampling round of the sentence in its cell",
    "position": "Position in the sampling order (0 to 99,999)",
    "gold_codes": "True classes, as EUNIS map codes",
    "gold_identifiers": "True classes, as EUNIS identifiers",
    "raw_output": "Full model answer",
    "finish_reason": "`stop` (answer ended) or `length` (cut at the token limit)",
    "predicted": "Classes the model named that exist in the list",
    "invalid": "Names the model gave that are not in the list",
    "parse_error": "Empty, `truncated` or `no_final_line`",
    "prompt_version, model_id, model_revision, dataset_revision, seed, engine, "
    "gpu, created_at": "Run details: prompt, model, source, seed, engine, GPU, time",
}


def columns_table() -> str:
    """Return the Markdown table that describes every result column."""
    rows = [
        f"| {', '.join(f'`{name}`' for name in names.split(', '))} | {text} |"
        for names, text in COLUMNS.items()
    ]
    return "\n".join(["| Column | Meaning |", "|---|---|", *rows])


def _broad_and_example(finest: list[EunisClass]) -> tuple[str, EunisClass]:
    broad = [c for c in finest if c.depth < MAX_LEVEL]
    example = next(c for c in finest if c.depth == MAX_LEVEL)
    return _code_list(broad), example


def _code_list(classes: list[EunisClass]) -> str:
    return ", ".join(f"`{c.identifier}`" for c in classes)


def render(metrics: pl.DataFrame, summary: Summary, legend: Legend, pool: int) -> str:
    """Return the full README of the results dataset."""
    counts = level_counts(legend)
    finest = candidates(legend)
    broad, example = _broad_and_example(finest)
    truncated = 100 * summary.truncated / summary.sentences
    body = f"""
# GeoReSeT Corpus Assessment

Can a language model tell what kind of habitat a place is, from one sentence about it?

[`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) read {summary.sentences:,} English sentences about places in Europe, taken from websites, Wikipedia, Wikivoyage and descriptions linked to OpenStreetMap places. For each sentence it named the EUNIS habitat classes it thought the place has. We compare its answer with the [EUNIS habitat map]({LEGEND_RECORD}) at that place.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Results

| Measure | Value |
|---|---|
| Sentences | {summary.sentences:,} |
| Classes the model can choose from | {len(finest)} |
| True classes per sentence (average) | {summary.gold_per_sentence:.2f} |
| Classes named by the model per sentence (average) | {summary.predicted_per_sentence:.2f} |
| Answers cut at {settings.MAX_NEW_TOKENS:,} tokens (counted as empty) | {truncated:.0f}% |

F1 goes from 0 to 1, higher is better. **Micro F1** pools all answers, so common classes weigh most. **Macro F1** scores each class on its own and averages them, so rare classes count as much as common ones. The **baseline** always answers `{summary.baseline_class}`, the most common true class (in {summary.baseline_share:.0%} of sentences).

{results_section(metrics, summary)}

## Task

- **Input:** one sentence.
- **Output:** any number of classes from a list of {len(finest)}: the most detailed classes of the EUNIS habitat map legend. That is {counts[MAX_LEVEL]} level-3 classes (for example `{example.identifier}` {example.name}) plus {len(finest) - counts[MAX_LEVEL]} classes that have no finer split ({broad}).
- **Truth:** the classes that cover at least 10% of the place's OpenStreetMap polygon on the EUNIS habitat map.
- **Levels:** EUNIS is a tree. Level 1 has {counts[1]} broad classes, level 2 has {counts[2]}, level 3 has {counts[3]}. Answers are given at the most detailed level and scored at all three: at level 1, `{example.identifier}` counts as `{example.path[0]}`. A class with no finer split keeps its name at every level.

## Prompt

Zero-shot: no examples. The full list of {len(finest)} classes is in every prompt.

```text
{prompt_example(legend)}
```

The last `FINAL:` line is read. Names not in the list are dropped (kept in `invalid`). An answer without a `FINAL:` line, or cut at the token limit, counts as empty.

## Settings

- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}.
- **Decoding:** greedy (always the most likely token), repetition penalty {settings.REPETITION_PENALTY}, up to {settings.MAX_NEW_TOKENS:,} new tokens. The chat template's thinking mode is off, but the model still reasons briefly in its answer before the `FINAL:` line.
- **Engine:** `{settings.ENGINE}`, on Grid'5000 GPUs.

## Sentences

- **Source:** [{settings.SOURCE_DATASET}](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), revision `{_short(settings.SOURCE_DATASET_REVISION)}`.
- **Kept:** sentences written in English, marked as describing land use, and linked to exactly one polygon that has an EUNIS label: {pool:,} sentences.
- **Sample:** each sentence gets its H3 cell (resolution 5, about 250 km²). Cells take turns: one sentence from every cell, then a second from every cell, and so on, in a fixed random order (seed {settings.SEED}). The first {summary.sentences:,} sentences are kept. Any first part of this order is spread evenly over the map, so the first 1,000 or 10,000 rows are fair smaller samples.

## Files

- `data/item-NNNNN.parquet`: {settings.ITEM_SIZE} sentences per file, in sampling order.
- `metrics.parquet`: the scores, per sample size and level.
- `assets/worldmap.png`: the map above.

{columns_table()}

## Limitations

- The truth comes from a modelled habitat map, not from the sentence. A sentence about a hotel may sit in a forest polygon.
- One prompt, no examples, no tuning.
- Source texts keep their own licences (ODbL, CC-BY-SA 4.0 and others).

Code: [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment).
"""
    return HEADER + body
