from collections.abc import Sequence

import h3
import numpy as np
import polars as pl

from georeset_corpus_assessment.card import KnnResults, PlaceResults, render
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.pipeline import Generation, RunConfig, build_rows
from georeset_corpus_assessment.scoring import score_prefixes, summarize

CONFIG = RunConfig(
    model_id="model",
    model_revision="rev",
    dataset_revision="data",
    seed=1,
    engine="fake",
    gpu="A100",
)


class FakeEngine:
    """Answer every prompt with one fixed text and count the calls."""

    def __init__(self, text: str = "FINAL: MA211") -> None:
        self.text = text
        self.calls = 0

    def generate(self, prompts: Sequence[list[dict[str, str]]]) -> list[Generation]:
        self.calls += 1
        return [Generation(self.text, "stop") for _ in prompts]


def make_order(count: int) -> pl.DataFrame:
    """Return a small order table with the columns the pipeline expects."""
    return pl.DataFrame(
        {
            "id": [f"s{index}" for index in range(count)],
            "text": [f"sentence {index}" for index in range(count)],
            "region": ["r"] * count,
            "polygon_id": [f"way/{index}" for index in range(count)],
            "cell": ["851fb467fffffff"] * count,
            "lat": [45.0] * count,
            "lon": [5.0] * count,
            "gold_codes": [[1101]] * count,
            "round": list(range(count)),
            "position": list(range(count)),
        },
        schema_overrides={"gold_codes": pl.List(pl.Int64)},
    )


RINGS = [[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0)]]


def make_results(legend: Legend) -> pl.DataFrame:
    """Return three scored sentences: a hit, a truncated answer and a miss."""
    answers = [
        Generation("FINAL: MA211", "stop"),
        Generation("x", "length"),
        Generation("nothing", "stop"),
    ]
    return build_rows(make_order(3), answers, legend, CONFIG, created_at="t")


def full_card(legend: Legend) -> str:
    """Return the card rendered with all three experiments."""
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    return render(
        metrics,
        summarize(rows),
        legend,
        pool=10,
        knn=knn_results(),
        places=place_results(),
    )


def knn_results() -> KnnResults:
    rows = [
        {
            "k": k,
            "sentences": 2,
            "level": level,
            "micro_f1": 0.1 * level,
            "macro_f1": 0.01 * level,
            "baseline_micro_f1": 0.3,
            "baseline_macro_f1": 0.03,
            "baseline": "URBAN",
            "labels": 3,
        }
        for k in (1, 5)
        for level in (1, 2, 3)
    ]
    summary = {
        "test_sentences": 2,
        "test_without_vector": 0,
        "train_sentences": 1500,
        "train_dropped_copies": 7,
        "train_without_vector": 3,
        "test_cells": 1,
        "train_cells": 4,
    }
    regions = pl.DataFrame(
        {"parent": ["82194ffffffffff", "821e9ffffffffff"], "test": [True, False]}
    )
    return KnnResults(pl.DataFrame(rows), summary, regions)


def place_results() -> PlaceResults:
    rows = [
        {
            "k": k,
            "bucket": name,
            "sentences": places,
            "level": level,
            "micro_f1": 0.1 * level + 0.01 * k,
            "macro_f1": 0.01 * level,
            "baseline_micro_f1": 0.3,
            "baseline_macro_f1": 0.03,
            "baseline": "URBAN",
            "labels": 3,
        }
        for k in (1, 5)
        for name, places in (("all", 30), ("1", 10), ("2-4", 20))
        for level in (1, 2, 3)
    ]
    return PlaceResults(pl.DataFrame(rows), {"test_places": 30, "train_places": 900})


PLACES = {"paris": (48.85, 2.35), "rome": (41.9, 12.5), "oslo": (59.9, 10.75)}


def cell(place: str) -> str:
    lat, lon = PLACES[place]
    return h3.latlng_to_cell(lat, lon, 5)


def nearest_by_dot(
    queries: np.ndarray, keys: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    scores = queries @ keys.T
    found = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return found, np.take_along_axis(scores, found, axis=1)
