from pathlib import Path

import polars as pl

from georeset_corpus_assessment.card import render, results_table
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.pipeline import Generation, build_rows
from georeset_corpus_assessment.publish import finalize, operations, result_files
from georeset_corpus_assessment.scoring import (
    most_frequent_gold,
    score_prefixes,
    summarize,
)
from support import CONFIG, make_order

RINGS = [[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0)]]


def results(legend: Legend) -> pl.DataFrame:
    answers = [
        Generation("FINAL: MA211", "stop"),
        Generation("x", "length"),
        Generation("nothing", "stop"),
    ]
    return build_rows(make_order(3), answers, legend, CONFIG, created_at="t")


def test_most_frequent_gold_breaks_ties_by_name() -> None:
    rows = pl.DataFrame({"gold_identifiers": [["B", "A"], ["A"], ["B"]]})
    assert most_frequent_gold(rows) == ("A", 2 / 3)


def test_score_prefixes_skips_prefixes_the_run_does_not_cover(legend: Legend) -> None:
    metrics = score_prefixes(results(legend), legend, prefixes=(1, 3, 5))
    assert sorted(set(metrics["prefix"].to_list())) == [1, 3]
    full = metrics.filter((pl.col("prefix") == 3) & (pl.col("level") == 3)).row(
        0, named=True
    )
    assert full["sentences"] == 3
    assert full["truncated"] == 1
    assert full["micro_f1"] == 0.5
    assert full["baseline_micro_f1"] == 1.0


def test_summary_counts_truncation_and_labels(legend: Legend) -> None:
    summary = summarize(results(legend))
    assert (summary.sentences, summary.truncated) == (3, 1)
    assert summary.gold_per_sentence == 1.0
    assert summary.predicted_per_sentence == 1 / 3
    assert (summary.baseline_class, summary.baseline_share) == ("MA211", 1.0)


def test_card_shows_the_full_run_and_the_smaller_samples(legend: Legend) -> None:
    rows = results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    card = render(metrics, summarize(rows))
    assert card.startswith("---\n")
    assert "config_name: predictions" in card
    assert "First 1 sentences: micro F1" in card
    assert "First 3 sentences" not in card
    assert "33% of answers were too long" in card
    assert "assets/worldmap.png" in card
    assert results_table(metrics, 3).count("\n") == 4


def test_finalize_and_operations_replace_the_old_runs(
    tmp_path: Path, legend: Legend
) -> None:
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    results(legend).write_parquet(out_dir / "item-00000.parquet")
    (out_dir / ".item-00001.7.tmp").write_text("")
    final = tmp_path / "final"
    metrics = finalize(out_dir, legend, final, RINGS, prefixes=(3,))
    assert metrics.height == 3
    assert (final / "README.md").exists()
    assert (final / "assets" / "worldmap.png").stat().st_size > 0
    assert [path.name for path in result_files(out_dir)] == ["item-00000.parquet"]
    ops = operations(
        out_dir, final, ["georeset-results/shard-00/part-00000.parquet", "README.md"]
    )
    paths = [op.path_in_repo for op in ops]
    assert paths == [
        "georeset-results/",
        "data/item-00000.parquet",
        "metrics.parquet",
        "README.md",
        "assets/worldmap.png",
    ]
