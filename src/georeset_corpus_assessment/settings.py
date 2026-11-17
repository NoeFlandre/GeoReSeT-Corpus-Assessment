"""Pinned sources, model and run size of the evaluation."""

from __future__ import annotations

SOURCE_DATASET = "NoeFlandre/GeoReSeT-Corpus"
SOURCE_DATASET_REVISION = "a631910c0642911c64f43c0107df260a9ba75ee9"
RESULTS_DATASET = "NoeFlandre/GeoReSeT-Corpus-Assessment"

# vLLM 0.34 has no GGUF loader, so the BF16 safetensors checkpoint is served instead.
MODEL_ID = "LiquidAI/LFM3-1.7B"
MODEL_REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
DTYPE = "bfloat16"
ENGINE = "vllm==0.34.0"
MAX_NEW_TOKENS = 4096
# The model's generation_config.json sets 1.1; Transformers applied it to the
# earlier greedy runs, and vLLM needs it explicitly.
REPETITION_PENALTY = 1.1
MAX_MODEL_LEN = 12288

SEED = 42
LIMIT = 100_000
ITEM_SIZE = 250
LEGEND_URL = "https://zenodo.org/records/16985100/files/eunis_legend_detailed.csv"

# Abaca GPU clusters with bfloat16 support (Ampere or newer) and at least 22 GB
# that accept this account's abaca jobs (the others answer "only besteffort").
CLUSTERS: dict[str, tuple[str, ...]] = {
    "nancy": ("granite", "gres", "gruss", "grat"),
    "grenoble": ("vercors17", "vercors16"),
    "rennes": ("abacus25", "abacus4", "abacus11"),
    "sophia": ("musa", "esterel41"),
}
