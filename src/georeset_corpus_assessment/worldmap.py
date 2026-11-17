"""World map of where the assessed sentences are, for the dataset card.

Land outlines come from Natural Earth (public domain), shipped with the
package. Each H3 cell of the sampling (resolution 5, about 250 km²) is drawn
as its hexagon, coloured by its number of sentences.
"""

from __future__ import annotations

import json
from importlib.resources import files
from typing import TYPE_CHECKING

import h3

from georeset_corpus_assessment.pool import H3_RESOLUTION

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl

LAND_FILE = "ne_110m_land.geojson"  # Natural Earth 5.1.2, public domain
Ring = list[tuple[float, float]]
MARGIN = 3.0


def load_land() -> list[Ring]:
    """Return the land outlines shipped with the package."""
    text = files(__package__).joinpath(LAND_FILE).read_text(encoding="utf-8")
    return land_rings(json.loads(text))


def land_rings(geojson: dict) -> list[Ring]:
    """Return the outer ring of every land polygon of a GeoJSON collection."""
    rings: list[Ring] = []
    for feature in geojson["features"]:
        geometry = feature["geometry"]
        polygons = (
            geometry["coordinates"]
            if geometry["type"] == "MultiPolygon"
            else [geometry["coordinates"]]
        )
        rings.extend([tuple(point) for point in polygon[0]] for polygon in polygons)
    return rings


def extent(rows: pl.DataFrame) -> tuple[float, float, float, float]:
    """Return the west, east, south and north limits around the data, with a margin."""
    return (
        max(-180.0, float(rows["lon"].min()) - MARGIN),  # ty: ignore[invalid-argument-type]
        min(180.0, float(rows["lon"].max()) + MARGIN),  # ty: ignore[invalid-argument-type]
        max(-90.0, float(rows["lat"].min()) - MARGIN),  # ty: ignore[invalid-argument-type]
        min(90.0, float(rows["lat"].max()) + MARGIN),  # ty: ignore[invalid-argument-type]
    )


def hexagons(rows: pl.DataFrame) -> tuple[list[Ring], list[int]]:
    """Return the outline (lon, lat) and sentence count of every H3 cell."""
    counts = rows.group_by("cell").len().sort("cell")
    outlines = [
        [(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]
        for cell in counts["cell"].to_list()
    ]
    return outlines, counts["len"].to_list()


def draw(rows: pl.DataFrame, rings: list[Ring], target: Path) -> Path:
    """Draw the sentence density over the land outlines and save it as PNG.

    Matplotlib is imported here so the GPU workers never need it.
    """
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.collections import PolyCollection  # noqa: PLC0415
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    figure, axes = plt.subplots(figsize=(14, 7), dpi=150)
    for ring in rings:
        xs, ys = zip(*ring, strict=True)
        axes.fill(xs, ys, color="#e4e4e4", edgecolor="#b0b0b0", linewidth=0.3)
    outlines, counts = hexagons(rows)
    cells = PolyCollection(outlines, array=counts, cmap="viridis")
    cells.set_linewidth(0)
    axes.add_collection(cells)
    label = f"Sentences per H3 cell (resolution {H3_RESOLUTION})"
    figure.colorbar(
        cells, ax=axes, shrink=0.6, label=label, ticks=MaxNLocator(integer=True)
    )
    west, east, south, north = extent(rows)
    axes.set_xlim(west, east)
    axes.set_ylim(south, north)
    axes.set_aspect("equal")
    axes.set_axis_off()
    axes.set_title(f"Where the {rows.height:,} sentences are")
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, bbox_inches="tight")
    plt.close(figure)
    return target
