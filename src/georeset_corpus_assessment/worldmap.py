"""World map of where the assessed sentences are, for the dataset card.

Land outlines come from Natural Earth (public domain), shipped with the
package. Each H3 cell of the sampling (resolution 5, about 250 km²) is drawn
as its hexagon, coloured by its number of sentences. A second map shows the
KNN split: the resolution-2 regions that hold the neighbours and the tests.
Matplotlib is imported only when drawing, so the GPU workers never need it.
"""

from __future__ import annotations

import json
from importlib.resources import files
from typing import TYPE_CHECKING

import h3

from georeset_corpus_assessment.pool import H3_RESOLUTION

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import polars as pl
    from matplotlib.axes import Axes
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

LAND_FILE = "assets/ne_110m_land.geojson"  # Natural Earth 5.1.2, public domain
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


def bounds(
    lons: Sequence[float], lats: Sequence[float]
) -> tuple[float, float, float, float]:
    """Return the west, east, south and north limits around points, with a margin."""
    return (
        max(-180.0, min(lons) - MARGIN),
        min(180.0, max(lons) + MARGIN),
        max(-90.0, min(lats) - MARGIN),
        min(90.0, max(lats) + MARGIN),
    )


def outline(cell: str) -> Ring:
    """Return the hexagon of an H3 cell as (lon, lat) points."""
    return [(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]


def hexagons(rows: pl.DataFrame) -> tuple[list[Ring], list[int]]:
    """Return the outline and sentence count of every H3 cell."""
    counts = rows.group_by("cell").len().sort("cell")
    return [outline(cell) for cell in counts["cell"].to_list()], counts["len"].to_list()


def draw(rows: pl.DataFrame, rings: list[Ring], target: Path) -> Path:
    """Draw the sentences per sampling cell over the land outlines, as PNG."""
    from matplotlib.collections import PolyCollection  # noqa: PLC0415
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    figure, axes = _land_map(rings)
    outlines, counts = hexagons(rows)
    cells = PolyCollection(outlines, array=counts, cmap="viridis", linewidths=0)
    axes.add_collection(cells)
    label = f"Sentences per H3 cell (resolution {H3_RESOLUTION})"
    figure.colorbar(
        cells, ax=axes, shrink=0.6, label=label, ticks=MaxNLocator(integer=True)
    )
    area = bounds(rows["lon"].to_list(), rows["lat"].to_list())
    return _save(figure, axes, area, f"Where the {rows.height:,} sentences are", target)


def draw_split(
    train: Sequence[str], test: Sequence[str], rings: list[Ring], target: Path
) -> Path:
    """Draw the training and test regions of the KNN split, as PNG."""
    figure, axes = _land_map(rings)
    axes.add_collection(_regions(train, "#4c78a8", "Neighbours"))
    axes.add_collection(_regions(test, "#f58518", "Test"))
    points = [point for cell in [*train, *test] for point in outline(cell)]
    area = bounds([lon for lon, _ in points], [lat for _, lat in points])
    axes.legend(loc="lower left")
    return _save(
        figure, axes, area, "Neighbour and test regions (H3 resolution 2)", target
    )


def _regions(cells: Sequence[str], colour: str, name: str) -> PolyCollection:
    from matplotlib.collections import PolyCollection  # noqa: PLC0415

    outlines = [outline(cell) for cell in cells]
    return PolyCollection(outlines, facecolors=colour, alpha=0.8, label=name)


def _land_map(rings: list[Ring]) -> tuple[Figure, Axes]:
    """Return a figure with the land drawn; Matplotlib is imported only here."""
    import matplotlib as mpl  # noqa: PLC0415

    mpl.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    figure, axes = plt.subplots(figsize=(14, 7), dpi=150)
    for ring in rings:
        xs, ys = zip(*ring, strict=True)
        axes.fill(xs, ys, color="#e4e4e4", edgecolor="#b0b0b0", linewidth=0.3)
    return figure, axes


def _save(
    figure: Figure,
    axes: Axes,
    area: tuple[float, float, float, float],
    title: str,
    target: Path,
) -> Path:
    import matplotlib.pyplot as plt  # noqa: PLC0415

    west, east, south, north = area
    axes.set_xlim(west, east)
    axes.set_ylim(south, north)
    axes.set_aspect("equal")
    axes.set_axis_off()
    axes.set_title(title)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, bbox_inches="tight")
    plt.close(figure)
    return target
