"""The chart of the landscape-score ablation: micro F1 per tenth of the photos."""

from dataclasses import replace
from pathlib import Path

import polars as pl

from georeset_corpus_assessment.comparison import Variant
from georeset_corpus_assessment.landscape import landscape
from georeset_corpus_assessment.landscape_figure import (
    landscape_figure,
    render_landscape_figure,
)
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def photo_pool(legend: Legend, task: str, scores: list[float]) -> Variant:
    """A photo pool of three photos: s0 is a hit, s1 and s2 are misses."""
    rows = make_results(legend)
    knn = rows.select("id", "gold_identifiers", "predicted").with_columns(k=pl.lit(1))
    return Variant(
        landuse="photos",
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=3,
        knn=knn_results(),
        folder=f"{task}/photos/gemma/",
        task=task,
        unit="photo",
        captioner="gemma",
        landscape=landscape(
            rows,
            knn,
            pl.DataFrame({"id": ["s0", "s1", "s2"], "score": scores}),
            legend,
        ),
    )


def test_one_panel_per_eval_with_both_methods(legend: Legend) -> None:
    pools = [
        photo_pool(legend, "eunis", [0.9, 0.5, 0.1]),
        photo_pool(legend, "worldcover", [0.1, 0.5, 0.9]),
    ]

    figure = landscape_figure(pools)

    panels = figure.get_axes()
    assert [axes.get_title() for axes in panels] == [
        "EUNIS habitats, photo captions",
        "WorldCover land cover, photo captions",
    ]
    labels = [line.get_label() for line in panels[0].get_lines()]
    assert labels == [
        "Gemma 4 E4B-it captions, language model",
        "Gemma 4 E4B-it captions, nearest neighbours (k=1)",
    ]


def test_the_title_counts_the_pools_whose_score_rises(legend: Legend) -> None:
    pools = [
        photo_pool(legend, "eunis", [0.9, 0.5, 0.1]),
        photo_pool(legend, "worldcover", [0.1, 0.5, 0.9]),
    ]

    title = landscape_figure(pools).texts[0].get_text()

    assert title == (
        "Language-model micro F1 is higher in the top than in the bottom "
        "landscape tenth for 1 of 2 photo pools"
    )


def test_pools_without_tables_are_left_out(legend: Legend, tmp_path: Path) -> None:
    pool = photo_pool(legend, "eunis", [0.9, 0.5, 0.1])

    path = render_landscape_figure([pool, replace(pool, landscape=None)], tmp_path)

    assert path == tmp_path / "assets" / "landscape.png"
    assert path.read_bytes().startswith(PNG_SIGNATURE)
    assert len(landscape_figure([pool]).get_axes()) == 1


def test_a_pool_without_neighbours_draws_the_model_alone(legend: Legend) -> None:
    pool = replace(photo_pool(legend, "eunis", [0.9, 0.5, 0.1]), knn=None)

    lines = landscape_figure([pool]).get_axes()[0].get_lines()

    assert [line.get_label() for line in lines] == [
        "Gemma 4 E4B-it captions, language model"
    ]
