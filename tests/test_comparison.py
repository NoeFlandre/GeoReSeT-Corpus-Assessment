"""The comparison card puts the two land-use pools side by side, yes then no."""

from dataclasses import replace

import polars as pl

from georeset_corpus_assessment.card import render
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.publish import variant_prefix
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results, place_results


def make_variant(legend: Legend, landuse: str, pool: int) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse=landuse,
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=pool,
        knn=knn_results(),
        places=place_results(),
    )


def test_pool_table_gives_yes_then_no(legend: Legend) -> None:
    text = render_comparison(
        make_variant(legend, "yes", pool=10), make_variant(legend, "no", pool=20)
    )
    assert "| Sentences in the pool | 10 / 20 |" in text


def test_llm_table_gives_yes_then_no_at_every_level(legend: Legend) -> None:
    yes = make_variant(legend, "yes", pool=10)
    no = make_variant(legend, "no", pool=20)
    no = replace(no, metrics=no.metrics.with_columns(micro_f1=pl.lit(0.5)))
    text = render_comparison(yes, no)
    full_run = yes.metrics.filter((pl.col("level") == 1) & (pl.col("prefix") == 3))
    yes_micro = full_run["micro_f1"][0]
    assert f"| 1 | {yes_micro:.3f} / 0.500 |" in text


def test_comparison_lists_the_configs_of_both_pools(legend: Legend) -> None:
    text = render_comparison(
        make_variant(legend, "yes", pool=10), make_variant(legend, "no", pool=20)
    )
    assert (
        "- config_name: yes-predictions\n"
        "  data_files: landuse-yes/data/*.parquet\n"
        "  default: true\n"
    ) in text
    assert (
        "- config_name: no-knn-metrics\n  data_files: landuse-no/knn/metrics.parquet\n"
    ) in text
    assert "landuse-no/knn_places/metrics.parquet" in text


def test_variant_card_for_the_no_pool_says_not_describing_land_use(
    legend: Legend,
) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    text = render(metrics, summarize(rows), legend, pool=10, landuse="no")
    assert "marked as not describing land use" in text
    assert "marked as describing land use" not in text


def test_other_round_pool_has_its_own_folder_and_configs(legend: Legend) -> None:
    gemma = replace(
        make_variant(legend, "yes", pool=30),
        labelling_round="gemma4-e4b-p2fb4856",
        knn=None,
        places=None,
    )
    text = render_comparison(
        make_variant(legend, "yes", pool=10),
        make_variant(legend, "no", pool=20),
        gemma,
    )
    assert (
        "- config_name: yes-gemma4-e4b-p2fb4856-predictions\n"
        "  data_files: landuse-yes-gemma4-e4b-p2fb4856/data/*.parquet\n"
    ) in text
    assert "landuse-yes-gemma4-e4b-p2fb4856/knn" not in text
    assert "## Labelling rounds: the yes pool of each round" in text
    assert "| Sentences in the pool | 10 / 30 |" in text


def test_default_round_keeps_the_landuse_folder() -> None:
    assert variant_prefix("yes") == "landuse-yes/"
    assert variant_prefix("yes", "gemma4-e4b-p2fb4856") == (
        "landuse-yes-gemma4-e4b-p2fb4856/"
    )


def test_no_pool_without_knn_is_described_not_required(legend: Legend) -> None:
    no = replace(make_variant(legend, "no", pool=20), knn=None, places=None)
    text = render_comparison(make_variant(legend, "yes", pool=10), no)
    assert "experiments 2 and 3 compare nothing" in text
    assert "## Experiment 2" not in text
    assert "| Test sentences, experiment 2 | " in text


def test_labeller_section_gives_lfm_then_gemma_at_level_one(legend: Legend) -> None:
    lfm = make_variant(legend, "yes", pool=10)
    gemma = replace(
        make_variant(legend, "yes", pool=30),
        labelling_round="gemma4-e4b-p2fb4856",
        knn=None,
        places=None,
    )
    gemma = replace(gemma, metrics=gemma.metrics.with_columns(micro_f1=pl.lit(0.5)))
    text = render_comparison(
        make_variant(legend, "yes", 10), make_variant(legend, "no", 20), gemma
    )
    full_run = lfm.metrics.filter((pl.col("level") == 1) & (pl.col("prefix") == 3))
    lfm_micro = full_run["micro_f1"][0]
    assert "| Sentences in the pool | 10 / 30 |" in text
    assert f"| 1 | {lfm_micro:.3f} / 0.500 |" in text
