"""Pinned sources, model and run size of the evaluation."""

from __future__ import annotations

SOURCE_DATASET = "NoeFlandre/GeoReSeT-Corpus"
SOURCE_DATASET_REVISION = "a631910c0642911c64f43c0107df260a9ba75ee9"
RESULTS_DATASET = "NoeFlandre/GeoReSeT-Corpus-Assessment"

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DTYPE = "bfloat16"
ENGINE = "vllm==0.34.0"
MAX_NEW_TOKENS = 4096
# Kept at 1.1 from the earlier runs so model comparisons stay fair.
REPETITION_PENALTY = 1.1
# The chat template reasons inside <think> unless this is False.
ENABLE_THINKING = False
MAX_MODEL_LEN = 16384

SEED = 42
LIMIT = 100_000
ITEM_SIZE = 250
LEGEND_URL = "https://zenodo.org/records/16985100/files/eunis_legend_detailed.csv"

# Abaca GPU clusters with bfloat16 support (Ampere or newer) and at least 40 GB,
# room for the 18 GB model and its cache, that accept this account's abaca jobs
# (the others answer "only besteffort").
CLUSTERS: dict[str, tuple[str, ...]] = {
    "nancy": ("granite", "gres", "gruss", "grat"),
    "grenoble": ("vercors17",),
    "rennes": ("abacus25", "abacus4"),
    "sophia": ("musa", "esterel41"),
}
