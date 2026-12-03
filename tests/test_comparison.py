"""The root card: scores side by side, the folders, and the dataset configs."""

from dataclasses import replace

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results, place_results

EUNIS_HEADER = (
    "| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 "
    "| Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |"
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


def test_folders_table_lists_each_pool_with_its_size(legend: Legend) -> None:
    text = render_comparison(
        [make_variant(legend, "yes", 10), make_variant(legend, "no", 20)]
    )
    yes_row = (
        "| [`eunis/sentences/yes/lfm/`](eunis/sentences/yes/lfm/README.md) "
        "| EUNIS habitats, corpus sentences | describes land use | 10 | LFM2.5-2.6B |"
    )
    no_row = (
        "| [`eunis/sentences/no/lfm/`](eunis/sentences/no/lfm/README.md) "
        "| EUNIS habitats, corpus sentences | does not | 20 | LFM2.5-2.6B |"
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
        [make_variant(legend, "yes", 10), make_variant(legend, "no", 20), gemma]
    )
    assert "Gemma 4 E4B-it, describes land use |" in text
    assert "[`eunis/sentences/yes/gemma/`]" in text
    assert (
        "- config_name: eunis-sentences-yes-gemma-predictions\n"
        "  data_files: eunis/sentences/yes/gemma/predictions.parquet\n"
    ) in text


def test_default_yes_predictions_are_the_default_config(legend: Legend) -> None:
    text = render_comparison(
        [make_variant(legend, "yes", 10), make_variant(legend, "no", 20)]
    )
    assert (
        "- config_name: eunis-sentences-yes-lfm-predictions\n"
        "  data_files: eunis/sentences/yes/lfm/predictions.parquet\n"
        "  default: true\n"
    ) in text


def test_pool_without_knn_lists_only_the_model_configs(legend: Legend) -> None:
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison([make_variant(legend, "yes", 10), no])
    assert "- config_name: eunis-sentences-no-lfm-predictions\n" in text
    assert "eunis-sentences-no-lfm-knn-metrics" not in text
    assert "eunis-sentences-no-lfm-places-metrics" not in text


def test_maps_show_each_pool_its_places_and_its_regions(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), polygon_map=True)
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison([yes, no])
    assert "(eunis/sentences/yes/lfm/assets/worldmap.png)" in text
    assert "(eunis/sentences/yes/lfm/assets/polygons.png)" in text
    assert "(eunis/sentences/yes/lfm/assets/knn_split.png)" in text
    assert "(eunis/sentences/no/lfm/assets/worldmap.png)" in text
    assert "eunis/sentences/no/lfm/assets/polygons.png" not in text
    assert "eunis/sentences/no/lfm/assets/knn_split.png" not in text


def test_worldcover_and_photo_pools_get_their_own_sections(legend: Legend) -> None:
    worldcover = replace(
        make_variant(legend, "yes", 40),
        knn=None,
        places=None,
        folder="worldcover/sentences/yes/lfm/",
        task="worldcover",
    )
    photos = replace(
        make_variant(legend, "photos", 50),
        knn=None,
        places=None,
        folder="eunis/photos/gemma/",
        unit="photo",
        captioner="gemma",
    )
    text = render_comparison([make_variant(legend, "yes", 10), worldcover, photos])
    assert "### WorldCover land cover, corpus sentences" in text
    assert "| Pool | Method | Micro F1 | Macro F1 |" in text
    assert "### EUNIS habitats, photo captions" in text
    assert "| Gemma 4 E4B-it captions |" in text
    assert "- config_name: worldcover-sentences-yes-lfm-predictions\n" in text
    assert "(eunis/photos/gemma/assets/worldmap.png)" in text
    assert text.count("default: true") == 1


def test_pending_work_is_listed_after_the_results(legend: Legend) -> None:
    text = render_comparison(
        [make_variant(legend, "yes", 10)],
        pending=["WorldCover on photo captions: running."],
    )
    assert "## Pending\n" in text
    assert "\n- WorldCover on photo captions: running.\n" in text
    assert text.index("## Results") < text.index("## Pending")


def test_no_pending_section_when_nothing_is_pending(legend: Legend) -> None:
    assert "## Pending" not in render_comparison([make_variant(legend, "yes", 10)])


def test_card_opens_with_a_summary_and_a_table_of_contents(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "## Table of contents" in text
    assert "- [How to use it](#how-to-use-it)" in text
    assert text.index("## What is it?") < text.index("## Results")


def test_no_relevance_table_without_both_pools(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "### Does the land-use label matter?" not in text


def test_sections_from_other_runs_are_kept_before_the_pending_list(
    legend: Legend,
) -> None:
    text = render_comparison(
        [make_variant(legend, "yes", 10)],
        pending=["More to come."],
        extras=["## Text quality\n\nScores by source.\n"],
    )
    assert "## Text quality\n\nScores by source.\n" in text
    assert text.index("## Results") < text.index("## Text quality")
    assert text.index("## Text quality") < text.index("## Pending")


def test_card_ends_with_limitations_licence_and_citation(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "## Limitations" in text
    assert "## Licence" in text
    assert "@misc{flandre2026georesetassessment," in text


def cells(variant: Variant, prefix: str = "") -> str:
    return " | ".join(
        f"{full_value(variant, f'{prefix}{metric}_f1', level):.3f}"
        for metric in ("micro", "macro")
        for level in (1, 2, 3)
    )


def test_results_give_micro_and_macro_f1_at_every_level(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    text = render_comparison([yes])
    assert EUNIS_HEADER in text
    assert (
        f"| LFM2.5-2.6B, describes land use | Language model | {cells(yes)} |" in text
    )
    assert f"|  | Baseline: most common class | {cells(yes, 'baseline_')} |" in text


def test_results_add_the_nearest_neighbours_of_a_pool(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert (
        "|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |"
    ) in text
    assert (
        "|  | Nearest neighbours per place, k=1 "
        "| 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |"
    ) in text
    assert (
        "|  | Baseline on the neighbour test "
        "| 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |"
    ) in text


def test_a_pool_without_neighbours_has_no_neighbour_rows(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), knn=None, places=None)
    assert "Nearest neighbours, k=" not in render_comparison([yes])


def test_photo_knn_without_places_lists_its_knn_but_no_place_configs(
    legend: Legend,
) -> None:
    photos = replace(
        make_variant(legend, "photos", 50),
        places=None,
        folder="worldcover/photos/gemma/",
        task="worldcover",
        unit="photo",
        captioner="gemma",
    )
    text = render_comparison([make_variant(legend, "yes", 10), photos])
    assert "- config_name: worldcover-eunis-photos-gemma-knn-metrics\n" in text
    assert "worldcover-eunis-photos-gemma-places" not in text
    assert "|  | Nearest neighbours, k=1 | 0.100 | 0.010 |" in text
    assert text.count("Nearest neighbours per place, k=") == 1


def test_relevance_table_compares_the_yes_and_no_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    no = make_variant(legend, "no", 20)
    text = render_comparison([yes, no])
    row = " | ".join(
        f"{full_value(yes, column, 1):.3f} | {full_value(no, column, 1):.3f} "
        f"| {full_value(yes, column, 1) - full_value(no, column, 1):+.3f}"
        for column in ("micro_f1", "macro_f1")
    )
    assert "### Does the land-use label matter?" in text
    assert f"| EUNIS habitats, corpus sentences | LFM2.5-2.6B | {row} |" in text


def test_at_a_glance_gives_each_eval_its_best_pool(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    text = render_comparison([yes])
    scores = " | ".join(
        f"{full_value(yes, column, 1):.3f}"
        for column in ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1")
    )
    assert (
        f"| EUNIS habitats, corpus sentences | 1 | LFM2.5-2.6B, describes land use "
        f"| {scores} |"
    ) in text
