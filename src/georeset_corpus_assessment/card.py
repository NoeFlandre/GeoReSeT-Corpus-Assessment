"""Render the dataset card of the results dataset from the scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.knn import SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from georeset_corpus_assessment.legend import MAX_LEVEL
from georeset_corpus_assessment.metrics import CONFIDENCE, RESAMPLES
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.places import ALL, BUCKETS
from georeset_corpus_assessment.prompt import build_messages, candidates
from georeset_corpus_assessment.scoring import F1_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from georeset_corpus_assessment.legend import EunisClass, Legend
    from georeset_corpus_assessment.scoring import Summary

META = """---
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
"""

KEPT = {
    "yes": "marked as describing land use",
    "no": "marked as not describing land use",
}
# Where a run's English comes from: (title suffix, the sentences kept).
SENTENCES = {
    "original": ("", "sentences written in English"),
    "translated": (
        ", translated",
        (
            "sentences written in other languages and machine-translated into "
            "English with NLLB-200 3.3B (the corpus' `text_en`)"
        ),
    ),
    "matched": (
        ", English in the translated cells",
        (
            "sentences written in English, in the H3 cells of the matching "
            "translated sample"
        ),
    ),
}


@dataclass(frozen=True)
class KnnResults:
    """What the KNN job wrote: scores per k and level, counts, and the regions."""

    metrics: pl.DataFrame
    summary: dict[str, int]
    regions: pl.DataFrame


@dataclass(frozen=True)
class PlaceResults:
    """What the per-place KNN job wrote: scores per k, size group and level."""

    metrics: pl.DataFrame
    summary: dict[str, int]


LEGEND_RECORD = settings.LEGEND_URL.split("/files/")[0]

_F1 = ("micro", "macro")
INTERVAL_NOTE = (
    f"- **Intervals:** each score is followed by its {CONFIDENCE:.0%} bootstrap "
    f"interval in brackets ({RESAMPLES:,} resamples of the texts with replacement, "
    "fixed seed). Two scores whose intervals overlap are not told apart."
)
RESULTS_HEADER = [
    "Level",
    "Model micro F1",
    "Model macro F1",
    "Baseline micro F1",
    "Baseline macro F1",
]


def _short(revision: str) -> str:
    return revision[:7]


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a Markdown table with one header row and one line per row."""
    lines = [f"| {' | '.join(header)} |", f"|{'---|' * len(header)}"]
    lines.extend(f"| {' | '.join(row)} |" for row in rows)
    return "\n".join(lines)


def scored(row: Mapping[str, Any], column: str) -> str:
    """Return a score to three decimals, then its 95% interval when the row has one."""
    value = f"{row[column]:.3f}"
    if f"{column}_low" not in row:
        return value
    return f"{value} [{row[f'{column}_low']:.3f}, {row[f'{column}_high']:.3f}]"


def results_table(metrics: pl.DataFrame, prefix: int) -> str:
    """Return the Markdown table of one prefix, one row per level."""
    rows = metrics.filter(metrics["prefix"] == prefix).sort("level")
    return markdown_table(
        RESULTS_HEADER,
        [
            [
                str(row["level"]),
                *(scored(row, column) for column in F1_COLUMNS),
            ]
            for row in rows.iter_rows(named=True)
        ],
    )


def results_section(
    metrics: pl.DataFrame, summary: Summary, unit: str = "sentence"
) -> str:
    """Return the table of the full run, the takeaway, and where smaller samples are."""
    prefixes = sorted(set(metrics["prefix"].to_list()))
    smaller = " and ".join(f"{prefix:,}" for prefix in prefixes[:-1])
    lines = [
        results_table(metrics, prefixes[-1]),
        "",
        f"**In short:** {takeaway(metrics, summary, unit)}",
    ]
    if smaller:
        lines += [
            "",
            f"Scores on the first {smaller} {unit}s are in `metrics.parquet`.",
        ]
    return "\n".join(lines)


def takeaway(metrics: pl.DataFrame, summary: Summary, unit: str = "sentence") -> str:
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
        f"({summary.predicted_per_sentence:.2f} against {summary.gold_per_sentence:.2f} per {unit}). "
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


def knn_table(metrics: pl.DataFrame) -> str:
    """Return one row per k and one for the baseline, micro then macro F1 per level."""
    header = ["k", "Micro F1 L1", "L2", "L3", "Macro F1 L1", "L2", "L3"]
    rows = [
        [str(k), *_scores(metrics.filter(pl.col("k") == k))]
        for k in sorted(set(metrics["k"].to_list()))
    ]
    first = metrics.filter(pl.col("k") == metrics["k"].min())
    baseline = f"Always `{first['baseline'][0]}`"
    rows.append([baseline, *_scores(first, "baseline_")])
    return markdown_table(header, rows)


def _scores(frame: pl.DataFrame, prefix: str = "") -> list[str]:
    """Return micro F1 at every level, then macro F1, of ``prefix`` columns."""
    rows = frame.sort("level").to_dicts()
    return [scored(row, f"{prefix}{metric}_f1") for metric in _F1 for row in rows]


def knn_section(knn: KnnResults) -> str:
    """Return the plain-words section of the nearest-neighbour test."""
    n = knn.summary
    cells = n["test_cells"] + n["train_cells"]
    missing = n["test_without_vector"]
    note = (
        f" {missing:,} test sentences have no stored embedding and are left out."
        if missing
        else ""
    )
    return f"""
## Experiment 2: nearest neighbours per sentence

No language model: each test sentence takes the habitat classes of the most similar sentences **from other regions**.

- **Regions:** the map is cut into H3 hexagons of resolution {SPLIT_RESOLUTION} (about 87,000 km²). {n["test_cells"]} of {cells} hexagons ({TEST_SHARE:.0%}, chosen at random with seed {settings.SEED}) are test regions.
- **Test:** the {n["test_sentences"]:,} sentences of experiment 1 that lie in test regions.{note}
- **Neighbours:** the {n["train_sentences"]:,} pool sentences in the other regions. {n["train_dropped_copies"]:,} more were left out because the same text is also in the test, and {n["train_without_vector"]:,} more have no stored embedding.
- **Similarity:** cosine between the corpus's own sentence embeddings (`microsoft/harrier-oss-v1-0.6b`).
- **Vote:** a class is predicted when at least {VOTE_SHARE:.0%} of the k nearest neighbours have it; if none does, the most frequent one is.

{knn_table(knn.metrics)}

![Neighbour and test regions](assets/knn_split.png)

Files: `knn/predictions.parquet` (classes per test sentence and k), `knn/neighbours.parquet` (the {max(knn.metrics["k"].to_list())} nearest neighbours of each test sentence, with their similarity), `knn/metrics.parquet` (the table above), `knn/regions.parquet` (each hexagon and whether it is a test region).
"""


def place_breakdown(metrics: pl.DataFrame) -> str:
    """Return micro F1 at levels 1 and 3 for each size group and k."""
    ks = sorted(set(metrics["k"].to_list()))
    header = ["Sentences per place", "Places", *(f"k={k}" for k in ks)]
    groups = metrics.filter(pl.col("bucket") != ALL)
    present = set(groups["bucket"].to_list())
    rows = [
        _bucket_row(groups.filter(pl.col("bucket") == name), name, ks)
        for _, name in BUCKETS
        if name in present
    ]
    return markdown_table(header, rows)


def _bucket_row(rows: pl.DataFrame, name: str, ks: list[int]) -> list[str]:
    cells = []
    for k in ks:
        levels = {row["level"]: row for row in rows.filter(pl.col("k") == k).to_dicts()}
        cells.append(
            f"{scored(levels[1], 'micro_f1')} / {scored(levels[MAX_LEVEL], 'micro_f1')}"
        )
    return [name, f"{rows['sentences'][0]:,}", *cells]


def place_section(places: PlaceResults) -> str:
    """Return the plain-words section of the per-place nearest-neighbour test."""
    n = places.summary
    overall = places.metrics.filter(pl.col("bucket") == ALL).drop("bucket")
    return f"""
## Experiment 3: nearest neighbours per place

The same test as experiment 2, but per place instead of per sentence: a place is one OpenStreetMap polygon, described by **all** its sentences.

- **Places:** a place's vector is the mean of its sentences' vectors. Its true classes are the polygon's.
- **Test:** the {n["test_places"]:,} test places are the polygons of experiment 2's test sentences, each with every pool sentence it has in the test regions.
- **Neighbours:** {n["train_places"]:,} places in the other regions, built the same way; a test place is never a neighbour.
- **Vote and scoring:** as in experiment 2.

{knn_table(overall)}

Micro F1 at levels 1 and 3, by how many sentences a place has:

{place_breakdown(places.metrics)}

Files: `knn_places/predictions.parquet` (classes per test place and k, with its number of sentences), `knn_places/metrics.parquet` (every level, k and size group).
"""


def front_matter(configs: str = "") -> str:
    """Return the YAML header of a card, with the dataset configs of the root card.

    The Hub reads configs only from the root README, so folder cards list none.
    """
    listed = f"configs:\n{configs}" if configs else ""
    return f"{META}{listed}---\n"


PHOTO_DATASET = settings.PHOTO_DATASET
# Scores per source language, for the runs on translated sentences.
LANGUAGES = "languages.parquet"
WORLDCOVER_RECORD = "https://esa-worldcover.org/en/data-access"


def render_worldcover_card(  # noqa: PLR0913
    metrics: pl.DataFrame,
    summary: Summary,
    pool: int,
    labelling_round: str,
    landuse: str,
    *,
    sentences: str = "original",
    languages: pl.DataFrame | None = None,
) -> str:
    """Return the full README of one WorldCover run: one level, eleven classes."""
    labeller = settings.LABELLER_NAMES.get(labelling_round, labelling_round)
    suffix, kept = SENTENCES[sentences]
    top = metrics.filter(pl.col("level") == 1)
    body = f"""
# GeoReSeT Corpus Assessment: WorldCover, sentences labelled by {labeller}{suffix}

How well does a language model name the land cover a sentence describes, worldwide? Each sentence is checked against [ESA WorldCover 2021]({WORLDCOVER_RECORD}), a 10 m land-cover map of the whole world with eleven classes. This eval is separate from the EUNIS one: it has its own prompt and its own sample.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Scoring

- **Truth:** every WorldCover class that covers at least 10% of the place's polygon.
- **Classes:** the eleven classes of the map, one level, no hierarchy.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers. **Macro F1** scores each class on its own and averages them.
- **Baseline:** always answer the most common true class of the sample.
{INTERVAL_NOTE}

## Sentences

- **Source:** [{settings.SOURCE_DATASET}](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), revision `{_short(settings.SOURCE_DATASET_REVISION)}`.
- **Kept:** {kept}, {KEPT[landuse]} by {labeller}, linked to exactly one polygon, anywhere in the world: {pool:,} sentences.
- **Sample:** the corpus sampler (round-robin over H3 cells, seed {settings.SEED}), keeping the first {summary.sentences:,} sentences whose polygon has a WorldCover class.
- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}, prompt `worldcover-zero-shot-v1`.

## Results

{results_section(top, summary)}
{language_section(languages, (1,))}"""
    return front_matter() + body


@dataclass(frozen=True)
class PhotoTask:
    """What a photo card says about one map: its question, truth, classes and levels."""

    title: str
    question: str
    truth: str
    classes: str
    model: str
    levels: tuple[int, ...]


PHOTO_TASKS = {
    "eunis": PhotoTask(
        title="",
        question="the habitat under the photo? A language model reads one caption and names the EUNIS habitat classes it thinks the place has. The model, the prompt and the scoring are the corpus eval's, so these numbers can be read beside the sentence runs.",
        truth="the single EUNIS class of the map's pixel under the photo's coordinates. Nodata pixels are dropped.",
        classes="answers use the classes of the map's legend.\n- **Levels:** EUNIS is a tree. Answers are scored at level 1, 2 and 3, as in the corpus.",
        model="",
        levels=(1, 2, 3),
    ),
    "worldcover": PhotoTask(
        title="WorldCover, ",
        question=f"the land cover under the photo, worldwide? A language model reads one caption and names the [ESA WorldCover 2021]({WORLDCOVER_RECORD}) classes it thinks the place has. The model, the prompt and the scoring are the WorldCover sentence eval's, so these numbers can be read beside the sentence runs.",
        truth="the single WorldCover class of the map's pixel under the photo's coordinates. Nodata pixels are dropped.",
        classes="the eleven classes of the map, one level, no hierarchy.",
        model=", prompt `worldcover-zero-shot-v1`",
        levels=(1,),
    ),
}


def render_photo_card(  # noqa: PLR0913
    metrics: pl.DataFrame,
    summary: Summary,
    pool: int,
    captioner: str,
    source_revision: str,
    *,
    task: str = "eunis",
) -> str:
    """Return the full README of one captioner's photo run, for the EUNIS or WorldCover map."""
    name, _, source = CAPTIONERS[captioner]
    about = PHOTO_TASKS[task]
    scored = metrics.filter(pl.col("level").is_in(about.levels))
    body = f"""
# GeoReSeT Corpus Assessment: {about.title}photo captions written by {name}

How much does a photo's caption tell about {about.question}

![Map of the photos: one hexagon per sampling area, coloured by number of photos](assets/worldmap.png)

## Scoring

- **Truth:** {about.truth}
- **Classes:** {about.classes}
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers. **Macro F1** scores each class on its own and averages them.
- **Baseline:** always answer the most common true class of the sample.
{INTERVAL_NOTE}

## Photos

- **Source:** [{PHOTO_DATASET}](https://huggingface.co/datasets/{PHOTO_DATASET}), revision `{_short(source_revision)}`. Captions by [{name}](https://huggingface.co/{source}).
- **Kept:** stored photos with both captions finished within the token budget and a classified pixel under them: {pool:,} photos.
- **Sample:** each photo gets its H3 cell (resolution 5). Cells take turns, one photo from every cell, then a second from every cell, in a fixed random order (seed {settings.SEED}). The first {summary.sentences:,} photos are kept.
- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}{about.model}.

## Results

{results_section(scored, summary, unit="photo")}

## Files

- `predictions.parquet`: the model's answer for each photo, with the photo, its gold class and its caption.
- `metrics.parquet`: the scores at every prefix, and `summary.json`: the run's record.
"""
    return front_matter() + body


def language_table(scores: pl.DataFrame, levels: Sequence[int]) -> str:
    """Return one row per source language: its sentences and F1 at each level."""
    header = ["Language", "Sentences"] + [
        f"L{level} {metric} F1" for level in levels for metric in _F1
    ]
    languages = scores["language"].unique(maintain_order=True).to_list()
    rows = [_language_row(scores, language, levels) for language in languages]
    return markdown_table(header, rows)


def _language_row(
    scores: pl.DataFrame, language: str, levels: Sequence[int]
) -> list[str]:
    own = scores.filter(pl.col("language") == language).sort("level")
    kept = own.filter(pl.col("level").is_in(list(levels)))
    cells = [
        scored(row, f"{metric}_f1")
        for row in kept.iter_rows(named=True)
        for metric in _F1
    ]
    return [f"`{language}`", f"{own['sentences'][0]:,}", *cells]


def language_section(scores: pl.DataFrame | None, levels: Sequence[int]) -> str:
    """Return the scores of the most common source languages, or nothing."""
    if scores is None:
        return ""
    return f"""
### By source language

The same answers, split by the language each sentence was translated from (the {scores["language"].n_unique()} most common; all in `{LANGUAGES}`):

{language_table(scores, levels)}
"""


def experiment_sections(knn: KnnResults | None, places: PlaceResults | None) -> str:
    """Return the sections of the nearest-neighbour experiments that ran."""
    return (knn_section(knn) if knn else "") + (place_section(places) if places else "")


def render(  # noqa: PLR0913
    metrics: pl.DataFrame,
    summary: Summary,
    legend: Legend,
    pool: int,
    *,
    knn: KnnResults | None = None,
    places: PlaceResults | None = None,
    landuse: str = "yes",
    labelling_round: str = settings.DEFAULT_ROUND,
    sentences: str = "original",
    languages: pl.DataFrame | None = None,
) -> str:
    """Return the full README of one land-use pool's results."""
    suffix, kept = SENTENCES[sentences]
    counts = level_counts(legend)
    finest = candidates(legend)
    broad, example = _broad_and_example(finest)
    truncated = 100 * summary.truncated / summary.sentences
    labeller = (
        ""
        if labelling_round == settings.DEFAULT_ROUND
        else f", labelled by {settings.LABELLER_NAMES.get(labelling_round, labelling_round)}"
    )
    body = f"""
# GeoReSeT Corpus Assessment: land use = {landuse}{labeller}{suffix}

How much does a sentence about a place tell about the habitat there? Three experiments on English sentences from the [GeoReSeT corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), all checked against the [EUNIS habitat map]({LEGEND_RECORD}):

1. **A language model reads each sentence** and names the habitat classes ({summary.sentences:,} sentences).
2. **Nearest neighbours per sentence:** each sentence takes the classes of the most similar sentences from other regions.
3. **Nearest neighbours per place:** the same, with all the sentences about a place pooled together.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Scoring

- **Truth:** the classes that cover at least 10% of the place's OpenStreetMap polygon on the EUNIS habitat map.
- **Classes:** answers use the {len(finest)} most detailed classes of the map's legend: {counts[MAX_LEVEL]} level-3 classes (for example `{example.identifier}` {example.name}) plus {len(finest) - counts[MAX_LEVEL]} classes with no finer split ({broad}).
- **Levels:** EUNIS is a tree. Level 1 has {counts[1]} broad classes, level 2 has {counts[2]}, level 3 has {counts[3]}. Answers are scored at all three: at level 1, `{example.identifier}` counts as `{example.path[0]}`. A class with no finer split keeps its name at every level.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers, so common classes weigh most. **Macro F1** scores each class on its own and averages them, so rare classes count as much as common ones.
- **Baseline:** always answer the most common true class of the test set.
{INTERVAL_NOTE}

## Sentences

- **Source:** [{settings.SOURCE_DATASET}](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), revision `{_short(settings.SOURCE_DATASET_REVISION)}`.
- **Kept:** {kept}, {KEPT[landuse]}, and linked to exactly one polygon that has an EUNIS label: {pool:,} sentences.
- **Sample:** each sentence gets its H3 cell (resolution 5, about 250 km²). Cells take turns: one sentence from every cell, then a second from every cell, and so on, in a fixed random order (seed {settings.SEED}). The first {summary.sentences:,} sentences are kept. Any first part of this order is spread evenly over the map, so the first 1,000 or 10,000 rows are fair smaller samples.

## Experiment 1: a language model reads each sentence

[`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) read each sentence and named the habitat classes it thought the place has. The baseline here answers `{summary.baseline_class}` (in {summary.baseline_share:.0%} of sentences).

| Measure | Value |
|---|---|
| Sentences | {summary.sentences:,} |
| True classes per sentence (average) | {summary.gold_per_sentence:.2f} |
| Classes named by the model per sentence (average) | {summary.predicted_per_sentence:.2f} |
| Answers cut at {settings.MAX_NEW_TOKENS:,} tokens (counted as empty) | {truncated:.0f}% |

{results_section(metrics, summary)}
{language_section(languages, (1, 2, 3))}
### Prompt

Zero-shot: no examples. The full list of {len(finest)} classes is in every prompt.

```text
{prompt_example(legend)}
```

The last `FINAL:` line is read. Names not in the list are dropped (kept in `invalid`). An answer without a `FINAL:` line, or cut at the token limit, counts as empty.

### Settings

- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}.
- **Decoding:** greedy (always the most likely token), repetition penalty {settings.REPETITION_PENALTY}, up to {settings.MAX_NEW_TOKENS:,} new tokens. The chat template's thinking mode is off, but the model still reasons briefly in its answer before the `FINAL:` line.
- **Engine:** `{settings.ENGINE}`, on Grid'5000 GPUs.

{experiment_sections(knn, places)}
## Files

- `predictions.parquet`: experiment 1, one row per sentence, in sampling order.
- `metrics.parquet`: experiment 1's scores, per sample size and level.
- `assets/worldmap.png`: the map above.

{columns_table()}

## Limitations

- The truth comes from a modelled habitat map, not from the sentence. A sentence about a hotel may sit in a forest polygon.
- Experiment 1 uses one prompt, no examples and no tuning.
- Source texts keep their own licences (ODbL, CC-BY-SA 4.0 and others).

Code: [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment).
"""
    return front_matter() + body
