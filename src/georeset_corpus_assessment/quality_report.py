"""Summary table and boxplots of the text quality audit, for the dataset card."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from georeset_corpus_assessment.quality import METRICS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from matplotlib.axes import Axes

TOP_LANGUAGES = 8
DIMENSIONS = ("source", "language")
OTHER = "other"
PALETTE = (
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#EECA3B",
    "#9D755D",
)
GREY = "#9E9E9E"
DPI = 150
BOX_SPAN = 0.8


def summarise(scores: pl.DataFrame, dimension: str) -> pl.DataFrame:
    """Return the count, median and quartiles of each metric per dataset and group.

    ``dimension`` is ``source`` or ``language``. Missing values are left out of
    each statistic. The table is long: one row per dataset, group and metric.
    """
    return pl.concat([_summarise_metric(scores, dimension, m) for m in METRICS])


def _summarise_metric(
    scores: pl.DataFrame,
    dimension: str,
    metric: str,
) -> pl.DataFrame:
    values = pl.col(metric)
    return (
        scores.group_by("dataset", dimension)
        .agg(
            values.drop_nulls().count().alias("n"),
            values.median().alias("median"),
            values.quantile(0.25, interpolation="linear").alias("q25"),
            values.quantile(0.75, interpolation="linear").alias("q75"),
        )
        .rename({dimension: "group"})
        .with_columns(
            pl.lit(dimension).alias("dimension"),
            pl.lit(metric).alias("metric"),
        )
        .select("dataset", "dimension", "group", "metric", "n", "median", "q25", "q75")
        .sort("dataset", "group")
    )


def top_languages(scores: pl.DataFrame, limit: int) -> list[str]:
    """Return the ``limit`` languages with the most texts, the most frequent first."""
    counts = (
        scores.group_by("language")
        .len()
        .sort(
            ["len", "language"],
            descending=[True, False],
        )
    )
    return counts["language"].head(limit).to_list()


def _colours(languages: Sequence[str]) -> dict[str, str]:
    colours = {
        language: PALETTE[index % len(PALETTE)]
        for index, language in enumerate(languages)
    }
    colours[OTHER] = GREY
    return colours


def _with_shown_language(
    scores: pl.DataFrame,
    languages: Sequence[str],
) -> pl.DataFrame:
    shown = pl.col("language").is_in(list(languages))
    return scores.with_columns(
        pl.when(shown).then(pl.col("language")).otherwise(pl.lit(OTHER)).alias("shown"),
    )


def _draw_boxes(
    axes: Axes,
    boxes: Sequence[tuple[list[float], str]],
    centre: float,
    width: float,
) -> None:
    """Draw one box per language of a category, in its colour; skip empty ones."""
    for offset, (values, colour) in enumerate(boxes):
        if not values:
            continue
        position = centre - BOX_SPAN / 2 + width * (offset + 0.5)
        box = axes.boxplot(
            values,
            positions=[position],
            widths=width * 0.9,
            patch_artist=True,
            showfliers=False,
        )
        box["boxes"][0].set_facecolor(colour)


def boxplot(scores: pl.DataFrame, metric: str, languages: Sequence[str]) -> Figure:
    """Draw one metric: boxes per dataset and source, one per shown language.

    Languages outside ``languages`` are pooled under ``other``. Missing values
    are left out of every box.
    """
    shown = [*languages, OTHER]
    colours = _colours(languages)
    labelled = _with_shown_language(scores, languages)
    categories = labelled.select("dataset", "source").unique().sort("dataset", "source")
    figure = Figure(figsize=(max(6.0, 1.2 * categories.height + 2), 4.8))
    axes = figure.add_subplot()
    width = BOX_SPAN / len(shown)
    for index, (dataset, source) in enumerate(categories.rows()):
        within = labelled.filter(
            (pl.col("dataset") == dataset) & (pl.col("source") == source),
        )
        boxes = [
            (
                within.filter(pl.col("shown") == language)[metric]
                .drop_nulls()
                .to_list(),
                colours[language],
            )
            for language in shown
        ]
        _draw_boxes(axes, boxes, index, width)
    axes.set_xticks(
        range(categories.height),
        labels=[f"{dataset} · {source}" for dataset, source in categories.rows()],
        rotation=45,
        ha="right",
    )
    axes.set_ylabel(metric)
    axes.legend(
        handles=[
            Patch(facecolor=colours[language], label=language) for language in shown
        ],
        title="language",
        fontsize=8,
    )
    figure.tight_layout()
    return figure


def render_figures(
    scores: pl.DataFrame,
    out_dir: Path,
    languages: int = TOP_LANGUAGES,
) -> list[Path]:
    """Write one boxplot per metric as ``boxplot-<metric>.png`` and return the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shown = top_languages(scores, languages)
    paths: list[Path] = []
    for metric in METRICS:
        path = out_dir / f"boxplot-{metric}.png"
        boxplot(scores, metric, shown).savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    return paths


def write_report(scores: pl.DataFrame, out_dir: Path) -> list[Path]:
    """Write ``summary.csv`` (by source and by language) and the boxplots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    pl.concat([summarise(scores, dimension) for dimension in DIMENSIONS]).write_csv(
        summary_path,
    )
    return [summary_path, *render_figures(scores, out_dir)]


_CARD_COLUMNS = (
    ("words", "Words", "{:.0f}"),
    ("sentences", "Sentences", "{:.0f}"),
    ("mtld", "MTLD", "{:.0f}"),
    ("duplicate_trigram_fraction", "Repeated 3-grams", "{:.3f}"),
    ("language_confidence", "Language confidence", "{:.3f}"),
)
_INTRO = (
    "Reference-free checks of the texts themselves, on up to 3,000 texts per source "
    "and language: word and sentence counts, MTLD, the share of characters in "
    "repeated word 3-grams, and the GlotLID confidence of the labelled language. "
    "The table gives medians by dataset and source. The full summary is in "
    "[`quality/summary.csv`](quality/summary.csv)."
)
_BOXPLOT_NOTE = (
    "Each boxplot covers one metric. Boxes are grouped by dataset and source and "
    "coloured by language: the eight most frequent languages, and the rest in grey."
)


def _table(summary: pl.DataFrame) -> str:
    """Return the markdown table: one row per dataset and source, medians per metric."""
    sources = summary.filter(pl.col("dimension") == "source")
    medians = {
        (row["dataset"], row["group"], row["metric"]): row["median"]
        for row in sources.iter_rows(named=True)
    }
    header = ["Dataset", "Source", "Texts", *(label for _, label, _ in _CARD_COLUMNS)]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * 2 + "---:|" * (len(header) - 2),
    ]
    counts = sources.filter(pl.col("metric") == "language_confidence").sort(
        ["dataset", "group"]
    )
    for row in counts.iter_rows(named=True):
        dataset, source = row["dataset"], row["group"]
        values = [
            dataset,
            source,
            f"{row['n']:,}",
            *(
                fmt.format(medians[(dataset, source, metric)])
                for metric, _, fmt in _CARD_COLUMNS
            ),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def quality_section(summary: pl.DataFrame) -> str:
    """Return the card section of the text quality audit, from its summary table."""
    figures = "\n".join(
        f"![Boxplots of {label.lower()} by dataset and source]"
        f"(quality/boxplot-{metric}.png)"
        for metric, label, _ in _CARD_COLUMNS
    )
    parts = ["## Text quality", _INTRO, _table(summary), figures, _BOXPLOT_NOTE]
    return "\n\n".join(parts) + "\n\n"
