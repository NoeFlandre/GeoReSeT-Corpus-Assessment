"""The root card: scores side by side, the folders, and the dataset configs."""

from dataclasses import replace

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results, place_results

BASELINE_CELLS = (
    ("micro_f1", 1),
    ("micro_f1", 3),
    ("baseline_micro_f1", 1),
    ("baseline_micro_f1", 3),
)


def make_variant(
    legend: Legend,
    landuse: str,
    pool: int,
    labelling_round: str = settings.DEFAULT_ROUND,
) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse=landuse,
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=pool,
        knn=knn_results(),
        places=place_results(),
        labelling_round=labelling_round,
    )


def full_value(variant: Variant, column: str, level: int) -> float:
    full = variant.metrics.filter(pl.col("prefix") == 3)
    return float(full.filter(pl.col("level") == level)[column][0])


def test_results_table_gives_micro_f1_and_baseline_per_pool(legend: Legend) -> None:
    yes = make_variant(legend, "yes", pool=10)
    no = make_variant(legend, "no", pool=20)
    text = render_comparison(yes, no)
    cells = " | ".join(
        f"{full_value(yes, column, level):.3f}" for column, level in BASELINE_CELLS
    )
    assert f"| LFM2.5-2.6B, describes land use | {cells} |" in text


def test_folders_table_lists_each_pool_with_its_size(legend: Legend) -> None:
    text = render_comparison(
        make_variant(legend, "yes", 10), make_variant(legend, "no", 20)
    )
    yes_row = (
        "| [`landuse-yes-lfm/`](landuse-yes-lfm/README.md) | describes land use "
        "| 10 | LFM2.5-2.6B |"
    )
    no_row = (
        "| [`landuse-no-lfm/`](landuse-no-lfm/README.md) | does not "
        "| 20 | LFM2.5-2.6B |"
    )
    assert yes_row in text
    assert no_row in text


def test_gemma_pool_has_its_own_row_folder_and_configs(legend: Legend) -> None:
    gemma = replace(
        make_variant(legend, "yes", 30, labelling_round="gemma4-e4b-p2fb4856"),
        knn=None,
        places=None,
    )
    text = render_comparison(
        make_variant(legend, "yes", 10), make_variant(legend, "no", 20), gemma
    )
    assert "Gemma 4 E4B-it, describes land use |" in text
    assert "[`landuse-yes-gemma/`]" in text
    assert (
        "- config_name: landuse-yes-gemma-predictions\n"
        "  data_files: landuse-yes-gemma/predictions.parquet\n"
    ) in text


def test_default_yes_predictions_are_the_default_config(legend: Legend) -> None:
    text = render_comparison(
        make_variant(legend, "yes", 10), make_variant(legend, "no", 20)
    )
    assert (
        "- config_name: landuse-yes-lfm-predictions\n"
        "  data_files: landuse-yes-lfm/predictions.parquet\n"
        "  default: true\n"
    ) in text


def test_pool_without_knn_lists_only_the_model_configs(legend: Legend) -> None:
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison(make_variant(legend, "yes", 10), no)
    assert "- config_name: landuse-no-lfm-predictions\n" in text
    assert "landuse-no-lfm-knn-metrics" not in text
    assert "landuse-no-lfm-places-metrics" not in text


def test_maps_show_each_pool_its_places_and_its_regions(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), polygon_map=True)
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison(yes, no)
    assert "(landuse-yes-lfm/assets/worldmap.png)" in text
    assert "(landuse-yes-lfm/assets/polygons.png)" in text
    assert "(landuse-yes-lfm/assets/knn_split.png)" in text
    assert "(landuse-no-lfm/assets/worldmap.png)" in text
    assert "landuse-no-lfm/assets/polygons.png" not in text
    assert "landuse-no-lfm/assets/knn_split.png" not in text
