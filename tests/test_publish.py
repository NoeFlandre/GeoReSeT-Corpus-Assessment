"""Commits name every file under its variant folder, and clear the old root files."""

from pathlib import Path

from georeset_corpus_assessment.publish import (
    comparison_operations,
    legacy_deletions,
    operations,
)


def test_operations_put_every_upload_under_the_variant_folder(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "item-00000.parquet").write_bytes(b"x")
    out = tmp_path / "final"
    out.mkdir()
    (out / "metrics.parquet").write_bytes(b"m")
    (out / "README.md").write_text("card", encoding="utf-8")
    knn = tmp_path / "knn"
    knn.mkdir()
    (knn / "metrics.parquet").write_bytes(b"k")

    paths = sorted(
        op.path_in_repo for op in operations(results, out, [knn], prefix="landuse-no/")
    )

    assert paths == [
        "landuse-no/README.md",
        "landuse-no/data/item-00000.parquet",
        "landuse-no/knn/metrics.parquet",
        "landuse-no/metrics.parquet",
    ]


def test_legacy_deletions_clear_the_root_except_the_comparison_card() -> None:
    paths = [
        "README.md",
        ".gitattributes",
        "metrics.parquet",
        "data/item-00000.parquet",
        "assets/worldmap.png",
        "landuse-yes/README.md",
    ]

    deleted = sorted(op.path_in_repo for op in legacy_deletions(paths))

    assert deleted == [
        "assets/worldmap.png",
        "data/item-00000.parquet",
        "metrics.parquet",
    ]


def test_comparison_operations_write_the_root_readme() -> None:
    (op,) = comparison_operations("# card")
    assert op.path_in_repo == "README.md"
    assert op.path_or_fileobj == b"# card"
