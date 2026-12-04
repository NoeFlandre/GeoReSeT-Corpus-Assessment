"""The chart of the landscape-score ablation, in the dark style shared with the maps.

One panel per photo eval: micro F1 at level 1 of each tenth of the sample, from
the lowest landscape scores to the highest, with its 95% interval as a band. Each
captioner has its colour; the language model is a solid line, the nearest
neighbours (at the k of the root card) a dashed one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from matplotlib.figure import Figure

from georeset_corpus_assessment.comparison import EVALS, best_k
from georeset_corpus_assessment.landscape import LANDSCAPE_FIGURE
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.worldmap import AMBER, BACKGROUND, COAST, MAGENTA, TEXT

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes

    from georeset_corpus_assessment.comparison import Variant
    from georeset_corpus_assessment.landscape import Landscape

DPI = 150
FONT = 12
TITLE_FONT = 15
COLOURS = {"gemma": AMBER, "lfm": MAGENTA}
BAND_ALPHA = 0.2


def landscape_figure(pools: list[Variant]) -> Figure:
    """Draw micro F1 per landscape-score tenth for every photo pool with tables."""
    shown = [(pool, pool.landscape) for pool in pools if pool.landscape is not None]
    panels = _panels(shown)
    figure = Figure(figsize=(7.0 * len(panels), 5.5), dpi=DPI, facecolor=BACKGROUND)
    figure.suptitle(_title(shown), color=TEXT, fontsize=TITLE_FONT)
    for index, (heading, members) in enumerate(panels):
        axes = figure.add_subplot(1, len(panels), index + 1)
        for pool, tables in members:
            _draw(axes, pool, tables)
        _style(axes, heading)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    return figure


type _Shown = list[tuple[Variant, Landscape]]


def _panels(shown: _Shown) -> list[tuple[str, _Shown]]:
    """Return each photo eval that has pools, with its pools, in card order."""
    by_eval: dict[tuple[str, str], _Shown] = {}
    for item in shown:
        by_eval.setdefault((item[0].task, item[0].unit), []).append(item)
    return [
        (heading, by_eval[task, unit])
        for task, unit, heading in EVALS
        if (task, unit) in by_eval
    ]


def _title(shown: _Shown) -> str:
    rises = sum(_rises(_tenths(tables, "model", None)) for _, tables in shown)
    return (
        "Language-model micro F1 is higher in the top than in the bottom "
        f"landscape tenth for {rises} of {len(shown)} photo pools"
    )


def render_landscape_figure(pools: list[Variant], out_dir: Path) -> Path:
    """Write the chart at its dataset path under ``out_dir``; return that path."""
    path = out_dir / LANDSCAPE_FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    landscape_figure(pools).savefig(path, facecolor=BACKGROUND, bbox_inches="tight")
    return path


def _tenths(tables: Landscape, method: str, k: int | None) -> pl.DataFrame:
    """Return one method's level-1 scores per tenth, lowest scores first."""
    rows = tables.scores.filter(
        pl.col("binning") == "decile",
        pl.col("level") == 1,
        pl.col("method") == method,
    )
    return (rows if k is None else rows.filter(pl.col("k") == k)).sort("bin")


def _rises(tenths: pl.DataFrame) -> bool:
    return tenths["micro_f1"][-1] > tenths["micro_f1"][0]


def _draw(axes: Axes, pool: Variant, tables: Landscape) -> None:
    """Draw a pool's language model, then its neighbours when it has them."""
    name, colour = CAPTIONERS[pool.captioner][0], COLOURS[pool.captioner]
    methods = [("model", None, "language model", "-")]
    if pool.knn is not None:
        k = best_k(pool.knn.metrics)
        methods.append(("knn", k, f"nearest neighbours (k={k})", "--"))
    for method, k, label, style in methods:
        tenths = _tenths(tables, method, k)
        axes.plot(
            tenths["bin"],
            tenths["micro_f1"],
            style,
            color=colour,
            linewidth=2,
            marker="o",
            label=f"{name} captions, {label}",
        )
        axes.fill_between(
            tenths["bin"],
            tenths["micro_f1_low"],
            tenths["micro_f1_high"],
            color=colour,
            alpha=BAND_ALPHA,
            linewidth=0,
        )


def _style(axes: Axes, heading: str) -> None:
    axes.set_title(heading, color=TEXT, fontsize=FONT + 1)
    axes.set_facecolor(BACKGROUND)
    axes.tick_params(colors=TEXT, labelsize=FONT)
    axes.set_xticks(range(1, 11))
    axes.set_xlabel(
        "Tenth of the photos by landscape score (1 = lowest)",
        color=TEXT,
        fontsize=FONT,
    )
    axes.set_ylabel("Micro F1, level 1", color=TEXT, fontsize=FONT)
    for spine in axes.spines.values():
        spine.set_color(COAST)
    axes.grid(color=COAST, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.legend(
        loc="best", facecolor=BACKGROUND, edgecolor=COAST, labelcolor=TEXT, fontsize=10
    )
