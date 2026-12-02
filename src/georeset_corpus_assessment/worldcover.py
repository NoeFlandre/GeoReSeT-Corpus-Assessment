"""ESA WorldCover v200 (2021): a worldwide land-cover ground truth, separate from EUNIS.

The 11 classes form a one-level legend, so the EUNIS scoring and parsing apply as is.
Polygons get the share of each class over their pixels, read through a VRT over the
public map tiles (no download); gold is every class at 0.1 or more, as for EUNIS.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment.labelling import Label, label_polygon
from georeset_corpus_assessment.pool import GOLD_MIN_SHARE

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

NODATA = 0
# Code, identifier, name: the map's legend.
CLASSES = (
    (10, "TREE_COVER", "Tree cover"),
    (20, "SHRUBLAND", "Shrubland"),
    (30, "GRASSLAND", "Grassland"),
    (40, "CROPLAND", "Cropland"),
    (50, "BUILT_UP", "Built-up"),
    (60, "BARE_SPARSE", "Bare or sparse vegetation"),
    (70, "SNOW_ICE", "Snow and ice"),
    (80, "PERMANENT_WATER", "Permanent water bodies"),
    (90, "HERBACEOUS_WETLAND", "Herbaceous wetland"),
    (95, "MANGROVES", "Mangroves"),
    (100, "MOSS_LICHEN", "Moss and lichen"),
)
BUCKET = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
TILE_DEGREES = 3
TILE_PIXELS = 36_000
NORTH, WEST, SOUTH, EAST = 84, -180, -60, 180
# Larger windows are read at a coarser scale, so a huge polygon stays a few reads.
MAX_PIXELS = 4_000_000


def legend_table() -> pl.DataFrame:
    """Return the classes in the layout of the EUNIS legend table, one level deep."""
    return pl.DataFrame(
        {
            "Code": [code for code, _, _ in CLASSES],
            "EUNIS1": [identifier for _, identifier, _ in CLASSES],
            "EUNIS2": [None] * len(CLASSES),
            "EUNIS3": [None] * len(CLASSES),
            "EUNIS1_name": [name for _, _, name in CLASSES],
            "EUNIS2_name": [None] * len(CLASSES),
            "EUNIS3_name": [None] * len(CLASSES),
        },
        schema_overrides={"EUNIS2": pl.String, "EUNIS3": pl.String},
    )


def tile_corner(key: str) -> tuple[int, int]:
    """Return the lower-left corner (lat, lon) named in a tile key."""
    corner = key.rsplit("_", 2)[-2]
    lat = int(corner[1:3]) * (1 if corner[0] == "N" else -1)
    lon = int(corner[4:7]) * (1 if corner[3] == "E" else -1)
    return lat, lon


def vrt(sources: Sequence[tuple[int, int, str]], tile_pixels: int = TILE_PIXELS) -> str:
    """Return a VRT over tiles given as (lat, lon, path) of each lower-left corner."""
    pixel = TILE_DEGREES / tile_pixels
    width = round((EAST - WEST) / pixel)
    height = round((NORTH - SOUTH) / pixel)
    blocks = "".join(_source(lat, lon, path, tile_pixels) for lat, lon, path in sources)
    return (
        f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">'
        "<SRS>EPSG:4326</SRS>"
        f"<GeoTransform>{WEST}, {pixel!r}, 0, {NORTH}, 0, {-pixel!r}</GeoTransform>"
        '<VRTRasterBand dataType="Byte" band="1">'
        f"<NoDataValue>{NODATA}</NoDataValue>{blocks}</VRTRasterBand></VRTDataset>"
    )


def _source(lat: int, lon: int, path: str, tile_pixels: int) -> str:
    x_off = (lon - WEST) // TILE_DEGREES * tile_pixels
    y_off = (NORTH - (lat + TILE_DEGREES)) // TILE_DEGREES * tile_pixels
    return (
        f'<SimpleSource><SourceFilename relativeToVRT="0">{path}</SourceFilename>'
        "<SourceBand>1</SourceBand>"
        f'<SrcRect xOff="0" yOff="0" xSize="{tile_pixels}" ySize="{tile_pixels}"/>'
        f'<DstRect xOff="{x_off}" yOff="{y_off}" '
        f'xSize="{tile_pixels}" ySize="{tile_pixels}"/></SimpleSource>'
    )


def tile_url(key: str) -> str:
    """Return the GDAL path that reads a tile over HTTP."""
    return f"/vsicurl/{BUCKET}/{key}"


def gold_codes(label: Label) -> list[int]:
    """Return the classes whose share reaches the gold minimum, as for EUNIS."""
    return [
        code
        for code, share in zip(label.codes, label.shares, strict=True)
        if share >= GOLD_MIN_SHARE
    ]


def label_polygons(
    geometries: Sequence[BaseGeometry], raster_path: Path | str
) -> list[Label]:
    """Return the WorldCover label of each WGS84 polygon (the map is in WGS84)."""
    import rasterio  # noqa: PLC0415

    with rasterio.open(raster_path) as src:
        return [label_polygon(g, src, NODATA, MAX_PIXELS) for g in geometries]
