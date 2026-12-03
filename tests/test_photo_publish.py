"""The photo card, a run's folder names, and a root cleanup that keeps photo folders."""

import polars as pl

from georeset_corpus_assessment.card import render_photo_card, takeaway
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.publish import legacy_deletions, sentences_folder
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import make_results


def test_photo_card_names_the_captioner_and_the_source(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    text = render_photo_card(
        metrics,
        summarize(rows),
        pool=10,
        captioner="gemma",
        source_revision="2d89d7c40c3f",
    )
    assert "photo captions written by Gemma 4 E4B-it" in text
    assert "single EUNIS class of the map's pixel" in text
    assert "revision `2d89d7c`" in text
    assert "Scores on the first 1 photos are in `metrics.parquet`." in text


def test_photo_card_for_lfm_names_lfm(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    text = render_photo_card(
        metrics, summarize(rows), pool=10, captioner="lfm", source_revision="abc"
    )
    assert "photo captions written by LFM3-VL-2B" in text


def test_takeaway_speaks_of_the_unit(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    summary = summarize(rows)
    assert "per photo" in takeaway(metrics, summary, "photo")
    assert "per sentence" in takeaway(metrics, summary)


def test_legacy_cleanup_keeps_the_photo_and_landuse_folders() -> None:
    paths = [
        "README.md",
        "photos-gemma/README.md",
        "landuse-yes-lfm/README.md",
        "old.parquet",
    ]
    deleted = [operation.path_in_repo for operation in legacy_deletions(paths)]
    assert deleted == ["old.parquet"]


def test_legacy_cleanup_removes_the_retired_folders_and_item_files() -> None:
    paths = [
        "landuse-yes-gemma4-e4b-p2fb4856/metrics.parquet",
        "landuse-yes-gemma/metrics.parquet",
        "landuse-yes-gemma/data/item-00000.parquet",
        "landuse-yes-gemma/predictions.parquet",
        "landuse-yes/metrics.parquet",
        "landuse-yes-lfm/metrics.parquet",
        "landuse-no/README.md",
        "landuse-no-lfm/README.md",
    ]
    deleted = [operation.path_in_repo for operation in legacy_deletions(paths)]
    assert deleted == [
        "landuse-no/README.md",
        "landuse-yes-gemma/data/item-00000.parquet",
        "landuse-yes-gemma4-e4b-p2fb4856/metrics.parquet",
        "landuse-yes/metrics.parquet",
    ]


def test_card_of_a_photo_run_is_the_photo_card(legend: Legend) -> None:
    from georeset_corpus_assessment.publish import CardInputs, _card  # noqa: PLC0415

    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(
        legend,
        [],
        10,
        landuse="photos",
        unit="photo",
        captioner="lfm",
        source_revision="abc1234",
    )
    text = _card(metrics, summarize(rows), inputs)
    assert "photo captions written by LFM3-VL-2B" in text


def test_card_of_a_worldcover_run_is_the_worldcover_card(legend: Legend) -> None:
    from georeset_corpus_assessment.publish import CardInputs, _card  # noqa: PLC0415

    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(
        legend,
        [],
        10,
        landuse="yes",
        task="worldcover",
        labelling_round="gemma4-e4b-p2fb4856",
    )
    text = _card(metrics, summarize(rows), inputs)
    assert "WorldCover, sentences labelled by Gemma 4 E4B-it" in text
    assert "marked as describing land use by Gemma 4 E4B-it" in text
    assert "| 2 |" not in text


def test_worldcover_card_of_a_no_pool_says_not_land_use(legend: Legend) -> None:
    from georeset_corpus_assessment.publish import CardInputs, _card  # noqa: PLC0415

    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(legend, [], 10, landuse="no", task="worldcover")
    text = _card(metrics, summarize(rows), inputs)
    assert "marked as not describing land use by LFM2.5-2.6B" in text


def test_worldcover_card_of_a_translated_run_has_its_languages(
    legend: Legend,
) -> None:
    from georeset_corpus_assessment.publish import CardInputs, _card  # noqa: PLC0415
    from georeset_corpus_assessment.scoring import language_scores  # noqa: PLC0415

    rows = make_results(legend).with_columns(
        pl.Series("language", ["fra_Latn", "deu_Latn", "deu_Latn"])
    )
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    languages = language_scores(rows, legend, ["deu_Latn", "fra_Latn"], "URBAN")
    inputs = CardInputs(
        legend, [], 10, landuse="yes", task="worldcover", sentences="translated"
    )
    text = _card(metrics, summarize(rows), inputs, languages)
    assert "sentences labelled by LFM2.5-2.6B, translated" in text
    assert "| `deu_Latn` | 2 |" in text
    assert "L2 micro F1" not in text


def test_legacy_cleanup_keeps_worldcover_folders() -> None:
    deleted = legacy_deletions(["worldcover-lfm/README.md"])
    assert deleted == []


def test_card_of_a_worldcover_photo_run_is_a_worldcover_photo_card(
    legend: Legend,
) -> None:
    from georeset_corpus_assessment.publish import CardInputs, _card  # noqa: PLC0415

    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(
        legend,
        [],
        10,
        landuse="photos",
        task="worldcover",
        unit="photo",
        captioner="gemma",
        source_revision="67fb36de102a1f0c49e1a011dafeb5fde3a30795",
    )
    text = _card(metrics, summarize(rows), inputs)
    assert "WorldCover, photo captions written by Gemma 4 E4B-it" in text
    assert "the single WorldCover class of the map's pixel under the photo" in text
    assert "prompt `worldcover-zero-shot-v1`" in text
    assert "sentences labelled by" not in text
    assert "EUNIS" not in text
    assert "| 2 |" not in text


def test_translated_and_matched_runs_name_their_folders() -> None:
    gemma = "gemma4-e4b-p2fb4856"
    assert sentences_folder("eunis", "translated", gemma) == (
        "landuse-yes-translated-gemma"
    )
    lfm = "lfm25-dspark-p2fb4856"
    assert sentences_folder("worldcover", "matched", lfm) == "worldcover-matched-lfm"
    assert legacy_deletions(["landuse-yes-matched-lfm/README.md"]) == []
