"""Characterisation tests: the rendered dataset cards must not change by accident.

The golden files were written from the code before the refactor. A refactor
that changes a byte of the card fails here; an intended change regenerates
them with ``GOLDEN_UPDATE=1 pytest tests/test_golden.py``.
"""

import os
from pathlib import Path

from georeset_corpus_assessment.card import render
from georeset_corpus_assessment.legend import Legend
from georeset_corpus_assessment.scoring import score_prefixes, summarize
from support import full_card, make_results

GOLDEN = Path(__file__).parent / "golden"


def check_golden(name: str, text: str) -> None:
    target = GOLDEN / name
    if os.environ.get("GOLDEN_UPDATE"):
        target.write_text(text, encoding="utf-8")
    assert text == target.read_text(encoding="utf-8")


def test_llm_only_card_is_unchanged(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    check_golden("card_llm_only.md", render(metrics, summarize(rows), legend, pool=10))


def test_full_card_with_both_experiments_is_unchanged(legend: Legend) -> None:
    check_golden("card_full.md", full_card(legend))
