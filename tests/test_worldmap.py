import polars as pl

from georeset_corpus_assessment.worldmap import extent, hexagons, land_rings, load_land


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


def test_extent_adds_a_margin_and_stays_on_the_globe() -> None:
    rows = pl.DataFrame({"lon": [-179.0, 10.0], "lat": [40.0, 89.0]})
    assert extent(rows) == (-180.0, 13.0, 37.0, 90.0)


def test_hexagons_count_sentences_per_cell() -> None:
    cell = "851fb467fffffff"
    rows = pl.DataFrame({"cell": [cell, cell, "851fb46ffffffff"]})
    outlines, counts = hexagons(rows)
    assert counts == [2, 1]
    assert len(outlines[0]) == 6
