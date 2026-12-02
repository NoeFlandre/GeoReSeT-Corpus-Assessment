from pathlib import Path

import h3
import polars as pl

from georeset_corpus_assessment.worldmap import (
    bounds,
    draw_polygons,
    draw_split,
    hexagons,
    land_rings,
    load_land,
    polygon_rings,
)


def test_land_rings_reads_polygons_and_multipolygons() -> None:
    square = [[0, 0], [1, 0], [1, 1], [0, 0]]
    geojson = {
        "features": [
            {"geometry": {"type": "Polygon", "coordinates": [square, square]}},
            {"geometry": {"type": "MultiPolygon", "coordinates": [[square], [square]]}},
        ]
    }
    rings = land_rings(geojson)
    assert len(rings) == 3
    assert rings[0][1] == (1, 0)


def test_the_packaged_land_outlines_load() -> None:
    assert len(load_land()) > 100


def test_bounds_add_a_margin_and_stay_on_the_globe() -> None:
    assert bounds([-179.0, 10.0], [40.0, 89.0]) == (-180.0, 13.0, 37.0, 90.0)


def test_hexagons_count_sentences_per_cell() -> None:
    cell = "851fb467fffffff"
    rows = pl.DataFrame({"cell": [cell, cell, "851fb46ffffffff"]})
    outlines, counts = hexagons(rows)
    assert counts == [2, 1]
    assert len(outlines[0]) == 6


def test_draw_split_shows_train_and_test_regions(tmp_path: Path) -> None:
    paris = h3.cell_to_parent(h3.latlng_to_cell(48.85, 2.35, 5), 2)
    rome = h3.cell_to_parent(h3.latlng_to_cell(41.9, 12.5, 5), 2)
    land = [[(0.0, 40.0), (15.0, 40.0), (15.0, 50.0), (0.0, 40.0)]]
    target = draw_split([paris], [rome], land, tmp_path / "split.png")
    assert target.stat().st_size > 0


def test_polygon_rings_split_multipolygons() -> None:
    from shapely.geometry import MultiPolygon, box  # noqa: PLC0415

    rings = polygon_rings(
        [box(0, 0, 1, 1), MultiPolygon([box(2, 2, 3, 3), box(4, 4, 5, 5)])]
    )
    assert len(rings) == 3
    assert rings[0][0] == (1.0, 0.0)


def test_draw_polygons_writes_a_map(tmp_path: Path) -> None:
    from shapely.geometry import box  # noqa: PLC0415

    land = [[(0.0, 40.0), (15.0, 40.0), (15.0, 50.0), (0.0, 40.0)]]
    target = draw_polygons([box(2.3, 48.8, 2.4, 48.9)], land, tmp_path / "places.png")
    assert target.stat().st_size > 0
