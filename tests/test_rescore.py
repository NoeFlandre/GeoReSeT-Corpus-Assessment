"""Rescoring a published pool: intervals added to its metrics and its card."""

from pathlib import Path

import polars as pl
import pytest

from georeset_corpus_assessment.card import (
    INTERVAL_NOTE,
    KnnResults,
    PlaceResults,
    render,
)
from georeset_corpus_assessment.knn import score_knn, score_languages
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.places import score_places
from georeset_corpus_assessment.rescore import folders_to_rescore, rescore
from georeset_corpus_assessment.scoring import (
    INTERVALS,
    language_scores,
    score_prefixes,
    summarize,
)
from support import knn_results, make_results, place_results

PREFIXES = (1, 3)


def neighbour_answers(legend: Legend) -> pl.DataFrame:
    rows = make_results(legend).select("id", "gold_identifiers", "predicted")
    return rows.join(pl.DataFrame({"k": [1, 5]}), how="cross")


def place_answers(legend: Legend) -> pl.DataFrame:
    return neighbour_answers(legend).with_columns(
        sentences=pl.lit(1), bucket=pl.lit("1")
    )


def card(
    legend: Legend,
    metrics: pl.DataFrame,
    knn: pl.DataFrame,
    places: pl.DataFrame,
    languages: pl.DataFrame | None = None,
) -> str:
    """The pool card, as ``render`` writes it, from the given score tables."""
    template_knn, template_places = knn_results(), place_results()
    return render(
        metrics,
        summarize(make_results(legend)),
        legend,
        pool=10,
        knn=KnnResults(knn, template_knn.summary, template_knn.regions),
        places=PlaceResults(places, template_places.summary),
        languages=languages,
    )


def published(folder: Path, legend: Legend) -> Path:
    """Write a pool folder as an older release left it: scores without intervals."""
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, PREFIXES).drop(INTERVALS)
    knn = score_knn(neighbour_answers(legend), legend).drop(INTERVALS)
    places = score_places(place_answers(legend), legend).drop(INTERVALS)
    (folder / "knn").mkdir(parents=True)
    (folder / "knn_places").mkdir()
    rows.write_parquet(folder / "predictions.parquet")
    metrics.write_parquet(folder / "metrics.parquet")
    neighbour_answers(legend).write_parquet(folder / "knn/predictions.parquet")
    knn.write_parquet(folder / "knn/metrics.parquet")
    place_answers(legend).write_parquet(folder / "knn_places/predictions.parquet")
    places.write_parquet(folder / "knn_places/metrics.parquet")
    (folder / "summary.json").write_text("{}", encoding="utf-8")
    older = card(legend, metrics, knn, places).replace(f"{INTERVAL_NOTE}\n", "")
    (folder / "README.md").write_text(older, encoding="utf-8")
    return folder


def test_rescore_adds_intervals_to_every_score_table(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)

    written = rescore(folder, legend)

    for name in (
        "metrics.parquet",
        "knn/metrics.parquet",
        "knn_places/metrics.parquet",
    ):
        assert folder / name in written
        assert set(INTERVALS) <= set(pl.read_parquet(folder / name).columns)


def test_rescore_rewrites_the_card_tables_with_intervals(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)

    written = rescore(folder, legend)

    expected = card(
        legend,
        pl.read_parquet(folder / "metrics.parquet"),
        pl.read_parquet(folder / "knn/metrics.parquet"),
        pl.read_parquet(folder / "knn_places/metrics.parquet"),
    )
    assert folder / "README.md" in written
    assert (folder / "README.md").read_text(encoding="utf-8") == expected
    assert "0.500 [0.000, 1.000]" in expected


def test_rescore_refuses_scores_it_cannot_reproduce(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)
    tampered = pl.read_parquet(folder / "metrics.parquet").with_columns(
        micro_f1=pl.lit(0.123)
    )
    tampered.write_parquet(folder / "metrics.parquet")

    with pytest.raises(ValueError, match=r"metrics\.parquet: the scores differ"):
        rescore(folder, legend)


def test_a_card_with_other_tables_is_left_as_it_is(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)
    (folder / "README.md").write_text("# Older card\n", encoding="utf-8")

    written = rescore(folder, legend)

    assert folder / "README.md" not in written
    assert (folder / "README.md").read_text(encoding="utf-8") == "# Older card\n"


def test_translated_pools_rescore_their_language_tables(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)
    rows = make_results(legend).with_columns(
        language=pl.Series(["fra_Latn", "fra_Latn", "deu_Latn"])
    )
    rows.write_parquet(folder / "predictions.parquet")
    old = language_scores(rows, legend, ["fra_Latn", "deu_Latn"], "MA211").drop(
        INTERVALS
    )
    old.write_parquet(folder / "languages.parquet")
    knn_old = score_languages(
        neighbour_answers(legend), rows, legend, ["fra_Latn", "deu_Latn"]
    ).drop(INTERVALS)
    knn_old.write_parquet(folder / "knn/languages.parquet")

    tables = [
        pl.read_parquet(folder / name)
        for name in (
            "metrics.parquet",
            "knn/metrics.parquet",
            "knn_places/metrics.parquet",
        )
    ]
    (folder / "README.md").write_text(card(legend, *tables, old), encoding="utf-8")

    written = rescore(folder, legend)

    assert folder / "README.md" in written
    assert "### By source language" in (folder / "README.md").read_text()
    for name in ("languages.parquet", "knn/languages.parquet"):
        assert folder / name in written
        new = pl.read_parquet(folder / name)
        assert set(INTERVALS) <= set(new.columns)
        assert new["language"].unique(maintain_order=True).to_list() == [
            "fra_Latn",
            "deu_Latn",
        ]


def test_only_pools_without_intervals_are_rescored(
    tmp_path: Path, legend: Legend
) -> None:
    published(tmp_path / "eunis/old", legend)
    done = published(tmp_path / "eunis/done", legend)
    rescore(done, legend)

    assert folders_to_rescore(tmp_path) == [tmp_path / "eunis/old"]


def test_neighbour_scores_without_their_answers_are_refused(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)
    (folder / "knn/predictions.parquet").unlink()

    with pytest.raises(ValueError, match="knn/ has scores but no predictions"):
        rescore(folder, legend)


def test_a_pool_without_a_card_has_its_tables_rescored(
    tmp_path: Path, legend: Legend
) -> None:
    folder = published(tmp_path, legend)
    (folder / "README.md").unlink()

    written = rescore(folder, legend)

    assert folder / "metrics.parquet" in written
    assert not (folder / "README.md").exists()


def test_the_interval_note_is_added_once(tmp_path: Path, legend: Legend) -> None:
    folder = published(tmp_path, legend)
    readme = folder / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(
            "of the test set.\n", f"of the test set.\n{INTERVAL_NOTE}\n"
        ),
        encoding="utf-8",
    )

    rescore(folder, legend)

    assert readme.read_text(encoding="utf-8").count(INTERVAL_NOTE) == 1


def test_rescore_refuses_tables_with_other_rows(tmp_path: Path, legend: Legend) -> None:
    folder = published(tmp_path, legend)
    metrics = pl.read_parquet(folder / "knn/metrics.parquet")
    metrics.filter(pl.col("k") == 1).write_parquet(folder / "knn/metrics.parquet")

    with pytest.raises(ValueError, match=r"metrics\.parquet: the scores differ"):
        rescore(folder, legend)


def test_a_card_without_neighbour_sections_still_gets_its_intervals(
    tmp_path: Path, legend: Legend
) -> None:
    # WorldCover and photo cards show the model's scores only, even when the
    # folder has nearest-neighbour tables.
    folder = published(tmp_path, legend)
    metrics = pl.read_parquet(folder / "metrics.parquet")
    older = render(metrics, summarize(make_results(legend)), legend, pool=10)
    (folder / "README.md").write_text(
        older.replace(f"{INTERVAL_NOTE}\n", ""), encoding="utf-8"
    )

    written = rescore(folder, legend)

    assert folder / "README.md" in written
    assert (folder / "README.md").read_text(encoding="utf-8") == render(
        pl.read_parquet(folder / "metrics.parquet"),
        summarize(make_results(legend)),
        legend,
        pool=10,
    )
