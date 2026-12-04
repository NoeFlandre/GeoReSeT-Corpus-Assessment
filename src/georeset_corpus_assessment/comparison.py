"""The root card of the assessment dataset: what it is, how each eval works, results.

Every published pool has a place: EUNIS and WorldCover, on corpus sentences and on
photo captions. The card reads like a dataset paper in short: a summary, how to load
the data, the method, the results, the limitations and how to cite it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import (
    ALL_SOURCES,
    BREAKDOWN_DIR,
    BY_SOURCE,
    GOLD_LABELS,
)
from georeset_corpus_assessment.card import (
    INTERVAL_NOTE,
    LEGEND_RECORD,
    SENTENCES,
    WORLDCOVER_RECORD,
    columns_table,
    front_matter,
    markdown_table,
    scored,
)
from georeset_corpus_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from georeset_corpus_assessment.knn import KS, SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_DIR,
    LANDSCAPE_FIGURE,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    SCORE_MODEL,
)
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.prompt import PROMPT_VERSION, WORLDCOVER_VERSION
from georeset_corpus_assessment.publish import (
    HERO,
    KNN_DIR,
    KNN_MAP,
    MAP,
    PLACES_DIR,
    POLYGON_MAP,
    variant_prefix,
)
from georeset_corpus_assessment.scoring import F1_COLUMNS
from georeset_corpus_assessment.worldcover import CLASSES as WORLDCOVER_CLASSES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from georeset_corpus_assessment.breakdown import Breakdown
    from georeset_corpus_assessment.card import KnnResults, PlaceResults
    from georeset_corpus_assessment.landscape import Landscape
    from georeset_corpus_assessment.scoring import Summary

CONFIG_FILES = (
    ("predictions", "predictions.parquet"),
    ("metrics", "metrics.parquet"),
    ("knn-predictions", f"{KNN_DIR}/predictions.parquet"),
    ("knn-neighbours", f"{KNN_DIR}/neighbours.parquet"),
    ("knn-metrics", f"{KNN_DIR}/metrics.parquet"),
    ("places-predictions", f"{PLACES_DIR}/predictions.parquet"),
    ("places-metrics", f"{PLACES_DIR}/metrics.parquet"),
    ("by-source", BY_SOURCE),
    ("gold-labels", GOLD_LABELS),
    ("landscape-metrics", LANDSCAPE_SCORES),
    ("landscape-gold-labels", LANDSCAPE_GOLD),
)
# The evals, in card order: (task, unit, heading).
EVALS = (
    ("eunis", "sentence", "EUNIS habitats, corpus sentences"),
    ("eunis", "photo", "EUNIS habitats, photo captions"),
    ("worldcover", "sentence", "WorldCover land cover, corpus sentences"),
    ("worldcover", "photo", "WorldCover land cover, photo captions"),
)
# Levels each task is scored at: EUNIS is a three-level tree, WorldCover is flat.
LEVELS = {"eunis": (1, 2, 3), "worldcover": (1,)}
_METRICS = ("micro", "macro")
_CONTENTS = (
    "What is it?",
    "At a glance",
    "What is being released",
    "How to use it",
    "How the evaluation works",
    "Results",
    "Maps",
    "Data fields",
    "Limitations",
    "Licence",
    "Citation",
)


@dataclass(frozen=True)
class Variant:
    """One pool's run: what the root card reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    ``folder`` is the pool's folder on the Hub; empty means the land-use pool's.
    ``breakdown`` holds its scores per source and gold class counts, once computed.
    ``landscape`` holds a photo pool's scores per landscape-score bin, once computed.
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
    sentences: str = "original"
    breakdown: Breakdown | None = None
    landscape: Landscape | None = None

    @property
    def prefix(self) -> str:
        """Return the pool's folder, ending with a slash."""
        return self.folder or variant_prefix(self.landuse, self.labelling_round)


def render_comparison(
    pools: list[Variant], pending: Sequence[str] = (), extras: Sequence[str] = ()
) -> str:
    """Return the root README: the story, the method, every eval's scores and maps.

    ``pending`` lists the runs not published yet, one line each; none hides the
    section. ``extras`` are whole ``## `` sections written by other runs, such as the
    text quality audit, kept after the results.
    """
    configs = "".join(configs_for(pool) for pool in pools)
    texts = sum(pool.summary.sentences for pool in pools)
    added = "".join(f"\n{section.strip()}\n" for section in extras)
    body = f"""
# GeoReSeT Corpus Assessment

![The eval: corpus sentences and photo captions go to a predictor (LLM or nearest neighbours) and to the land-cover map at their place (EUNIS or WorldCover); F1 with 95% intervals compares the two, per source, place, label and language.]({HERO})

> Can a language model tell what the land looks like from one sentence, or one photo caption, about a place? {texts:,} graded answers from {len(pools)} runs, scored against two land-cover maps.

## Table of contents

{_table_of_contents()}

## What is it?

[GeoReSeT](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) collects texts tied to places on Earth: sentences from OpenStreetMap and the web, each linked to the polygon it describes, and captions written by vision models for [geotagged photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). This dataset measures how much those texts say about the land around the place.

A fixed language model, [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}), reads one text and names the land classes it thinks the place has. Its answer is scored against an independent land-cover map:

- the [EUNIS habitat map]({LEGEND_RECORD}) for Europe, a three-level tree of habitats;
- [ESA WorldCover 2021]({WORLDCOVER_RECORD}) for the whole world, {len(WORLDCOVER_CLASSES)} land-cover classes at 10 m.

A second method needs no language model at all: each text takes the classes of its nearest neighbours in embedding space, from other parts of the world.

The texts come in pools. Corpus sentences are split by a labelling model into those that describe land use (`yes`) and those that do not (`no`), so the evals also show whether that label picks the informative sentences. Photo captions come from two captioning models on the same photos.

## At a glance

Micro and macro F1 at level 1 of the best pool of each eval, against a baseline that always answers the most common true class. F1 goes from 0 to 1; higher is better.

{glance_table(pools)}

## What is being released

One folder per run. Each holds the model's answer for every text (`predictions.parquet`), the scores (`metrics.parquet`), the run's record (`summary.json`), its maps (`assets/`) and its own card with the full detail. Runs with nearest neighbours add `knn/` (per text) and `knn_places/` (per place).

{folders_table(pools)}

## How to use it

Every file is a dataset config named after its folder and file: `<folder>-predictions`, `<folder>-metrics`, and for nearest neighbours `<folder>-knn-predictions`, `<folder>-knn-neighbours`, `<folder>-knn-metrics`, `<folder>-places-predictions` and `<folder>-places-metrics`.

```python
from datasets import load_dataset

answers = load_dataset("{settings.RESULTS_DATASET}", "{_config_name(pools[0])}-predictions", split="train")
```

To read many files, download the repository once and read it locally:

```python
import polars as pl
from huggingface_hub import snapshot_download

root = snapshot_download("{settings.RESULTS_DATASET}", repo_type="dataset", allow_patterns=["*/metrics.parquet", "*/summary.json"])
metrics = pl.read_parquet(f"{{root}}/{pools[0].prefix}metrics.parquet")
```

Rows are in sampling order, so the first 1,000 or 10,000 rows of a predictions file are a fair, evenly spread smaller sample. Their scores are in `metrics.parquet`.

## How the evaluation works

### The two maps

- **EUNIS habitats (Europe).** The [EUNIS habitat map]({LEGEND_RECORD}) gives each pixel a habitat from a three-level tree: level 1 has broad groups such as forest or grassland, level 3 has detailed habitats. Answers use the most detailed classes and are scored at all three levels: at level 1, a detailed class counts as its broad group.
- **ESA WorldCover 2021 (world).** [WorldCover]({WORLDCOVER_RECORD}) has {len(WORLDCOVER_CLASSES)} classes at 10 m: {_worldcover_names()}. One level, no tree.

### The texts

- **Corpus sentences.** From [`{settings.SOURCE_DATASET}`](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) at revision `{settings.SOURCE_DATASET_REVISION[:7]}`: English sentences linked to exactly one OpenStreetMap polygon that has a class on the map. A labelling model ({_labellers()}) marked each sentence as describing land use or not; the two answers make the `yes` and `no` pools.
- **Photo captions.** From [`{settings.PHOTO_DATASET}`](https://huggingface.co/datasets/{settings.PHOTO_DATASET}) at revision `{settings.PHOTO_DATASET_REVISION[:7]}`: photos whose captions by both captioners ({_captioners()}) finished within the token budget and that have a classified pixel under them. Both captioners describe the same photos.

### The truth

- **A sentence:** every class that covers at least 10% of its place's polygon on the map.
- **A photo:** the single class of the map's pixel under the photo. Nodata pixels are dropped.

### The sample

Each text gets its H3 cell (resolution 5, about 250 km²). Cells take turns in a fixed random order (seed {settings.SEED}): one text from every cell, then a second from every cell, and so on. The first {settings.LIMIT:,} texts of each pool are kept, so the sample spreads over the map instead of piling up where texts are dense.

### The model

[`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) at revision `{settings.MODEL_REVISION[:7]}`, {settings.DTYPE}, served with `{settings.ENGINE}`. Zero-shot: the prompt holds the full class list and no examples (`{PROMPT_VERSION}` for EUNIS, `{WORLDCOVER_VERSION}` for WorldCover). Greedy decoding, repetition penalty {settings.REPETITION_PENALTY}, up to {settings.MAX_NEW_TOKENS:,} new tokens, thinking mode off. The model reasons briefly and ends with a `FINAL:` line; names outside the list are dropped, and an answer without that line, or cut at the token limit, counts as empty. The exact prompt is in each EUNIS folder's card.

### The scores

- **Micro F1** pools every answer, so common classes weigh most. **Macro F1** scores each class on its own and averages them, so rare classes count as much as common ones.
- **Baseline:** always answer the most common true class of the sample. It is strong on micro F1 where one class dominates, and near zero on macro F1.
{INTERVAL_NOTE}

### Nearest neighbours

No language model: a test text takes the classes of its k most similar texts **from other regions** (k in {", ".join(str(k) for k in KS)}).

- **Regions:** H3 hexagons of resolution {SPLIT_RESOLUTION}; {TEST_SHARE:.0%} of them, picked at random, hold the test texts, the rest the neighbours. Texts that also appear in the test are removed from the neighbours.
- **Similarity:** cosine between the corpus's own sentence embeddings, [`{EMBEDDING_MODEL}`](https://huggingface.co/{EMBEDDING_MODEL}).
- **Vote:** a class is predicted when at least {VOTE_SHARE:.0%} of the k neighbours have it; if none does, the most frequent one is.
- **Per place:** the same, with one vector per polygon, the mean of its sentences' vectors.

## Results

{results_section(pools)}
{relevance_section(pools)}{breakdown_section(pools)}{landscape_section(pools)}{added}{pending_section(pending)}
## Maps

Where each sample was drawn from: the texts per H3 cell, the places (polygons) the sentences are about, and, for nearest neighbours, the neighbour and test regions.

{maps_section(pools)}

## Data fields

Every `predictions.parquet` has one row per text, in sampling order. For photos, `text` is the caption and `polygon_id` the photo id; the gold codes are the map's codes of the task.

{columns_table()}

## Limitations

- **The truth is a model too.** Both maps are classifications of satellite data, with their own errors. A sentence about a hotel may sit in a forest polygon, and the pixel under a photo is not always what the camera saw.
- **A polygon is not a sentence.** The truth covers the whole polygon, while a sentence may speak of one building in it.
- **One model, one prompt.** No examples, no tuning and no second reader. Other models or prompts may score differently.
- **English only, uneven coverage.** OpenStreetMap, the web and photo sites cover some places far better than others; the sample spreads over the map but cannot add texts where there are none.
- **Nearest-neighbour k.** The results show the k with the best per-text micro F1 at level 1, chosen on the test set; each folder's card lists every k.

## Licence

The results and code are released for research. The texts inside the predictions keep their own licences: OpenStreetMap data is under ODbL 1.0, web sentences under their sources' licences (CC BY-SA 4.0 and others), as listed in the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}). Photo captions describe photos whose licences are in the [photo dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). The code is MIT: [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment).

## Citation

```bibtex
@misc{{flandre2026georesetassessment,
  author       = {{Flandre, No{{\\'e}}}},
  title        = {{GeoReSeT Corpus Assessment}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{settings.RESULTS_DATASET}}}}}
}}
```
"""
    return front_matter(configs) + body


def _table_of_contents() -> str:
    return "\n".join(f"- [{title}](#{_anchor(title)})" for title in _CONTENTS)


def _anchor(title: str) -> str:
    kept = "".join(c for c in title.lower() if c.isalnum() or c in " -")
    return kept.replace(" ", "-")


def _worldcover_names() -> str:
    return ", ".join(name.lower() for _, _, name in WORLDCOVER_CLASSES)


def _labellers() -> str:
    return " or ".join(settings.LABELLER_NAMES.values())


def _captioners() -> str:
    return " and ".join(name for name, _, _ in CAPTIONERS.values())


def glance_table(pools: list[Variant]) -> str:
    """Return one row per eval: how many pools, the best one, its scores, baseline.

    The matched English pools are controls for the translated runs, not part of
    the corpus: they are left out here and shown with the translated runs only.
    """
    rows = []
    for task, unit, heading in EVALS:
        members = _corpus_members(pools, task, unit)
        if not members:
            continue
        best = max(members, key=lambda pool: _level_one(pool, "micro_f1"))
        row = _level_one_row(best)
        rows.append(
            [
                heading,
                str(len(members)),
                _pool_name(best),
                *(scored(row, column) for column in F1_COLUMNS),
            ]
        )
    return markdown_table(
        [
            "Eval",
            "Pools",
            "Best pool",
            "Micro F1",
            "Macro F1",
            "Baseline micro F1",
            "Baseline macro F1",
        ],
        rows,
    )


def results_section(pools: list[Variant]) -> str:
    """Return one table per eval that has pools, under its heading."""
    return "\n\n".join(
        f"### {heading}\n\n{results_table(members)}"
        for heading, members in _evals(pools)
    )


def _evals(pools: list[Variant]) -> list[tuple[str, list[Variant]]]:
    """Return the heading and the pools of each eval that has pools, in card order."""
    groups = [(heading, _members(pools, task, unit)) for task, unit, heading in EVALS]
    return [(heading, members) for heading, members in groups if members]


_NONE = "-"
# Slices smaller than this are marked on the card: their scores are indicative only.
SMALL_SLICE = 100
# Gold classes shown next to each source's scores.
GOLD_MIX = 3


def breakdown_section(pools: list[Variant]) -> str:
    """Return the scores per source and the gold classes of each eval, or nothing.

    Only pools whose tables are computed are shown.
    """
    groups = _evals([pool for pool in pools if pool.breakdown is not None])
    if not groups:
        return ""
    by_source, gold = _per_eval(groups, source_table), _per_eval(groups, gold_table)
    return f"""
### Scores by source

Micro and macro F1 at level 1 on the texts of each source alone: OpenStreetMap descriptions, websites, Wikipedia and Wikivoyage for the corpus, the photo platform for photos. These are slices of the runs above, not new samples, so their sizes differ, and each interval is drawn from the slice's own texts: where two sources' intervals overlap, the card does not tell them apart. † marks a slice of fewer than {SMALL_SLICE} texts, its scores in italics: read them as indicative only. The sources also differ in the places they describe, so a score gap can come from easier gold classes rather than better text: `Gold classes` gives each source's most frequent level-1 classes in the model's sample, with their share of class occurrences. Nearest neighbours are at the k of the table above, on their own test set. Every level and k is in each folder's `breakdown/by_source.parquet`, and every class of every source in `breakdown/gold_labels.parquet`.

{by_source}

### Gold classes

How often each level-1 class is the truth in each pool's whole sample: share of all class occurrences, then the number of texts. A sentence's truth holds every class that covers at least 10% of its polygon, so one sentence can hold several classes; each class is counted once per text that holds it. A photo has exactly one class. Every level, and the neighbours' test set, is in each folder's `breakdown/gold_labels.parquet`.

{gold}
"""


# The landscape-score thirds, lowest scores first.
THIRDS = ("bottom", "middle", "top")


def landscape_section(pools: list[Variant]) -> str:
    """Return the chart of photo scores per landscape-score tenth, or nothing.

    One line gives the gap between the top and the bottom third; each photo pool's
    own card has the table, with each third's class mix.
    """
    shown = [pool.landscape for pool in pools if pool.landscape is not None]
    if not shown:
        return ""
    gaps = [_third_gap(tables) for tables in shown]
    return f"""
### Scores by landscape score

Does a caption say more about the land when its photo shows the land? Photos are ranked by their [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}) landscape score: from the third with the lowest scores to the third with the highest, language-model micro F1 at level 1 moves by {min(gaps):+.3f} to {max(gaps):+.3f} across the {len(shown)} photo pools. The thirds are not reweighted, and their classes differ (more built-up land at the bottom, more vegetation at the top): each photo folder's card gives the table and each third's class mix.

![Micro F1 at level 1 of each tenth of the photos, from the lowest landscape scores to the highest, per eval, captioner and method.]({LANDSCAPE_FIGURE})
"""


def _third_gap(tables: Landscape) -> float:
    """Return the model's level-1 micro F1 in the top third minus the bottom one."""
    thirds = _thirds(tables).filter(pl.col("method") == "model").sort("bin")
    return thirds["micro_f1"][-1] - thirds["micro_f1"][0]


def _thirds(tables: Landscape) -> pl.DataFrame:
    return tables.scores.filter(pl.col("binning") == "tercile", pl.col("level") == 1)


def pool_landscape_section(pool: Variant, tables: Landscape) -> str:
    """Return a photo pool's own section: its scores and class mix per third."""
    return f"""## Landscape score

Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}), as published with the [photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}): high for open views of the land, low for close-ups, people, text and maps. The sample is ranked by that score and cut into thirds of equal size, each scored on its own (micro and macro F1 at level 1, 95% intervals). The thirds are not reweighted to one class mix: `Gold classes` gives each third's most frequent classes, so a gap between thirds can come from easier classes as well as from better captions. Nearest neighbours are at the k with the best micro F1, on their own test photos. Every level, k and tenth is in `{LANDSCAPE_SCORES}`, every class of every part in `{LANDSCAPE_GOLD}`.

{_third_table(pool, tables)}

"""


def _third_table(pool: Variant, tables: Landscape) -> str:
    gold = tables.gold.filter(
        pl.col("binning") == "tercile",
        pl.col("sample") == "model",
        pl.col("level") == 1,
    )
    thirds = _thirds(tables)
    knn = (
        thirds.filter(
            pl.col("method") == "knn", pl.col("k") == best_k(pool.knn.metrics)
        )
        if pool.knn is not None
        else thirds.clear()
    )
    rows = [
        [
            THIRDS[row["bin"] - 1],
            f"{row['score_low']:.1e} to {row['score_high']:.1e}",
            *_slice(row),
            _gold_mix(gold.filter(pl.col("bin") == row["bin"])),
            *_slice(
                next(iter(knn.filter(pl.col("bin") == row["bin"]).to_dicts()), None)
            ),
        ]
        for row in thirds.filter(pl.col("method") == "model").to_dicts()
    ]
    return markdown_table(
        [
            "Third",
            "Landscape scores",
            "Photos",
            "Micro F1",
            "Macro F1",
            "Gold classes",
            "Neighbour photos",
            "Neighbour micro F1",
            "Neighbour macro F1",
        ],
        rows,
    )


def _per_eval(
    groups: list[tuple[str, list[Variant]]], table: Callable[[list[Variant]], str]
) -> str:
    return "\n\n".join(f"#### {heading}\n\n{table(pools)}" for heading, pools in groups)


def source_table(pools: list[Variant]) -> str:
    """Return each pool's level-1 scores per source, model then neighbours."""
    rows = [
        row
        for pool in pools
        if pool.breakdown is not None
        for row in _source_rows(pool, pool.breakdown)
    ]
    return markdown_table(
        [
            "Pool",
            "Source",
            "Texts",
            "Micro F1",
            "Macro F1",
            "Gold classes",
            "Neighbour texts",
            "Neighbour micro F1",
            "Neighbour macro F1",
        ],
        rows,
    )


def _source_rows(pool: Variant, tables: Breakdown) -> list[list[str]]:
    level_one = tables.by_source.filter(pl.col("level") == 1)
    model = level_one.filter(pl.col("method") == "model")
    knn = (
        level_one.filter(
            pl.col("method") == "knn", pl.col("k") == best_k(pool.knn.metrics)
        )
        if pool.knn is not None
        else level_one.clear()
    )
    gold = _level_one_gold(tables)
    return [
        [
            _pool_name(pool) if index == 0 else "",
            row["source"],
            *_slice(row),
            _gold_mix(gold.filter(pl.col("source") == row["source"])),
            *_slice(
                next(
                    iter(knn.filter(pl.col("source") == row["source"]).to_dicts()), None
                )
            ),
        ]
        for index, row in enumerate(model.to_dicts())
    ]


def _slice(row: dict[str, Any] | None) -> list[str]:
    """Return a slice's size and its two scores, small slices marked."""
    if row is None:
        return [_NONE] * 3
    scores = [scored(row, column) for column in ("micro_f1", "macro_f1")]
    if row["texts"] < SMALL_SLICE:
        return [f"{row['texts']:,} †", *(f"_{score}_" for score in scores)]
    return [f"{row['texts']:,}", *scores]


def _gold_mix(gold: pl.DataFrame) -> str:
    """Return a source's most frequent gold classes and their shares."""
    return (
        ", ".join(
            f"`{identifier}` {share:.0%}"
            for identifier, share in gold.head(GOLD_MIX)
            .select("identifier", "share")
            .iter_rows()
        )
        or _NONE
    )


def gold_table(pools: list[Variant]) -> str:
    """Return the level-1 gold classes of the pools' samples, most frequent first."""
    tables = [(pool, pool.breakdown) for pool in pools if pool.breakdown is not None]
    gold = [_whole_sample_gold(table) for _, table in tables]
    names = [_pool_name(pool) for pool, _ in tables]
    return markdown_table(["Class", *names], _gold_rows(gold))


def _gold_rows(gold: list[pl.DataFrame]) -> list[list[str]]:
    """Return one row per class: its label, then its share in each pool."""
    return [
        [_class_label(identifier, name), *(_share(frame, identifier) for frame in gold)]
        for identifier, name in _classes(gold)
    ]


def _classes(gold: list[pl.DataFrame]) -> list[tuple[str, str | None]]:
    """Return the classes of every pool, the most texts first."""
    classes = (
        pl.concat(gold)
        .group_by("identifier", "name")
        .agg(pl.col("texts").sum())
        .sort(["texts", "identifier"], descending=[True, False])
    )
    return [(identifier, name) for identifier, name, _ in classes.iter_rows()]


def _level_one_gold(tables: Breakdown) -> pl.DataFrame:
    return tables.gold_labels.filter(pl.col("sample") == "model", pl.col("level") == 1)


def _whole_sample_gold(tables: Breakdown) -> pl.DataFrame:
    gold = _level_one_gold(tables)
    return gold.filter(pl.col("source") == ALL_SOURCES)


def _class_label(identifier: str, name: str | None) -> str:
    return f"`{identifier}` {name}" if name else f"`{identifier}`"


def _share(gold: pl.DataFrame, identifier: str) -> str:
    found = gold.filter(pl.col("identifier") == identifier)
    if found.is_empty():
        return _NONE
    return f"{found['share'][0]:.1%} ({found['texts'][0]:,})"


def relevance_section(pools: list[Variant]) -> str:
    """Return the yes pool against the no pool of each labeller, or nothing."""
    rows = [
        _relevance_row(heading, name, pair["yes"], pair["no"])
        for task, unit, heading in EVALS
        for labelling_round, name in settings.LABELLER_NAMES.items()
        if {"yes", "no"}
        <= (pair := _by_landuse(_members(pools, task, unit), labelling_round)).keys()
    ]
    if not rows:
        return ""
    table = markdown_table(
        [
            "Eval",
            "Labeller",
            "Micro F1, yes",
            "Micro F1, no",
            "Difference",
            "Macro F1, yes",
            "Macro F1, no",
            "Difference",
        ],
        rows,
    )
    return f"""
### Does the land-use label matter?

F1 at level 1 of the same model on the sentences a labeller marked as describing land use (`yes`), and on the others (`no`). A positive difference means the label picks sentences that say more about the land. The difference is clear only where the two intervals do not overlap.

{table}
"""


def _by_landuse(pools: list[Variant], labelling_round: str) -> dict[str, Variant]:
    return {
        pool.landuse: pool for pool in pools if pool.labelling_round == labelling_round
    }


def _relevance_row(heading: str, name: str, yes: Variant, no: Variant) -> list[str]:
    cells = [heading, name]
    yes_row, no_row = _level_one_row(yes), _level_one_row(no)
    for column in ("micro_f1", "macro_f1"):
        difference = yes_row[column] - no_row[column]
        cells += [
            scored(yes_row, column),
            scored(no_row, column),
            f"{difference:+.3f}",
        ]
    return cells


_QUALITY_PENDING = "- **Text quality audit:**"


def splice_quality(readme: str, section: str) -> str:
    """Return a published root card with the text quality ``section`` before its maps.

    The pending line for the audit is dropped (see ``splice_section``).
    """
    kept = "".join(
        line
        for line in readme.splitlines(keepends=True)
        if not line.startswith(_QUALITY_PENDING)
    )
    return splice_section(kept, section)


def splice_section(readme: str, section: str, anchor: str = "Maps") -> str:
    """Return a published card with ``section`` placed before its ``anchor`` section.

    The maps section ends every root card, so it is the default anchor. An earlier
    copy of the section (same ``## `` heading) is replaced. Every other section of
    the card is kept as it is.
    """
    if f"\n## {anchor}\n" not in readme:
        message = f"the card has no {anchor} section to splice before"
        raise ValueError(message)
    heading = section.splitlines()[0]
    without_old = re.sub(
        rf"^{re.escape(heading)}\n.*?(?=^## )",
        "",
        readme,
        flags=re.DOTALL | re.MULTILINE,
    )
    return without_old.replace(f"\n## {anchor}\n", f"\n{section}## {anchor}\n", 1)


def pending_section(pending: Sequence[str]) -> str:
    """Return the runs still to come, one bullet each, or nothing."""
    if not pending:
        return ""
    items = "\n".join(f"- {line}" for line in pending)
    return f"\n## Pending\n\nRuns that are not published yet. This card is updated as they land.\n\n{items}\n"


def _corpus_members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools without the matched English controls."""
    return [pool for pool in _members(pools, task, unit) if pool.sentences != "matched"]


def _members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    return [pool for pool in pools if pool.task == task and pool.unit == unit]


def results_table(pools: list[Variant]) -> str:
    """Return every method's micro and macro F1 at every level, pool by pool.

    Each pool shows the language model and its baseline, then, when it has them, the
    nearest neighbours at the k with the best micro F1 at level 1, per text and per
    place, with the baseline of their own test set.
    """
    levels = LEVELS[pools[0].task]
    header = ["Pool", "Method", *_score_names(levels)]
    rows = [row for pool in pools for row in _pool_rows(pool, levels)]
    return markdown_table(header, rows)


def _score_names(levels: tuple[int, ...]) -> list[str]:
    if len(levels) == 1:
        return [f"{metric.capitalize()} F1" for metric in _METRICS]
    return [
        f"{metric.capitalize()} F1, L{level}" for metric in _METRICS for level in levels
    ]


def _pool_rows(pool: Variant, levels: tuple[int, ...]) -> list[list[str]]:
    full = _full_run(pool.metrics)
    methods = [
        ("Language model", full, ""),
        ("Baseline: most common class", full, "baseline_"),
    ]
    if pool.knn is not None:
        k = best_k(pool.knn.metrics)
        methods.append((f"Nearest neighbours, k={k}", _at_k(pool.knn.metrics, k), ""))
        if pool.places is not None:
            places = pool.places.metrics.filter(pl.col("bucket") == "all")
            methods.append(
                (f"Nearest neighbours per place, k={k}", _at_k(places, k), "")
            )
        methods.append(
            ("Baseline on the neighbour test", _at_k(pool.knn.metrics, k), "baseline_")
        )
    return [
        [
            _pool_name(pool) if index == 0 else "",
            method,
            *_scores(frame, prefix, levels),
        ]
        for index, (method, frame, prefix) in enumerate(methods)
    ]


def best_k(metrics: pl.DataFrame) -> int:
    """Return the k with the best micro F1 at level 1, the smallest on a tie."""
    level_one = metrics.filter(pl.col("level") == 1)
    return int(level_one.sort(["micro_f1", "k"], descending=[True, False])["k"][0])


def _at_k(metrics: pl.DataFrame, k: int) -> pl.DataFrame:
    return metrics.filter(pl.col("k") == k)


def _scores(frame: pl.DataFrame, prefix: str, levels: tuple[int, ...]) -> list[str]:
    rows = {row["level"]: row for row in frame.to_dicts()}
    return [
        scored(rows[level], f"{prefix}{metric}_f1")
        for metric in _METRICS
        for level in levels
    ]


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

    A pool lists its nearest-neighbour files only for the experiments it has.
    """
    name = _config_name(variant)
    return "".join(
        f"- config_name: {name}-{experiment}\n  data_files: {variant.prefix}{path}\n"
        f"{_default_flag(variant, experiment)}"
        for experiment, path in _config_files(variant)
    )


def _config_files(variant: Variant) -> list[tuple[str, str]]:
    """Return the (experiment, file) pairs that the pool has."""
    has = {
        KNN_DIR: variant.knn is not None,
        PLACES_DIR: variant.places is not None,
        BREAKDOWN_DIR: variant.breakdown is not None,
        LANDSCAPE_DIR: variant.landscape is not None,
    }
    return [item for item in CONFIG_FILES if has.get(item[1].rpartition("/")[0], True)]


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
    """Return the config prefix: the pool's folder path, with hyphens for the slashes."""
    return variant.prefix.rstrip("/").replace("/", "-")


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
    return f"{_maker(pool)}, {_meaning(pool)}{SENTENCES[pool.sentences][0]}"


def _level_one(pool: Variant, column: str) -> float:
    return float(_level_one_row(pool)[column])


def _level_one_row(pool: Variant) -> dict[str, Any]:
    full = _full_run(pool.metrics)
    return full.filter(pl.col("level") == 1).to_dicts()[0]


def _full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())
