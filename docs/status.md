# Status and handoff

Where the work stands and what is next. Read this first when you pick the project up. Last update: 2026-12-02.

This repository is one of three in GeoReSeT. The data flow between them is in the corpus README. Every open item is a GitHub issue labelled `pending`.

## Ground rules

- **All compute runs on Grid'5000**, in the `abaca` queue. CPU jobs use `-p gpu_count=0`. Laptops and frontends are for editing code, deploying with `scripts/g5k/deploy.sh <login>`, and ssh only.
- Checks run as a job: `scripts/g5k/check.sh` runs `make check` on the compute site. Formatting fixes run on a copy inside a job, and the files are copied back.
- Hugging Face Hub: pace every read (one file per request, backoff on HTTP 429). Do not use `hf://` glob scans; they caused a request storm once.
- `main` is the only long-lived branch. Work goes on a short-lived branch, merged to `main` and then deleted.
- Commit and push only when the owner asks.

## Done

| Item | Where |
|---|---|
| EUNIS evaluation, LFM labels, land use yes and no | Hub `landuse-yes/`, `landuse-no/` |
| EUNIS evaluation, Gemma labels, land use yes | Hub `eunis/sentences/yes/gemma/` |
| Root card (results, folders, method, use), published | `comparison.py`, `scripts/g5k/publish_eunis.sh` |
| Model and revision recorded in every `summary.json` | `summary.json` |
| EUNIS raster labelling ported from the earlier evaluation repository | `labelling.py` |
| Refactor: dead code and duplicate tables removed | |
| Pinned to the photo dataset revision `67fb36d` | `settings.PHOTO_DATASET_REVISION` |
| Republished the Assessment Hub dataset (24 files, tag v1.0) | Hub |
| Merged pull requests: pinned photo revision, evaluation on `main`, MIT license and citation, command renamed `georeset-assess`, layout (one predictions file per folder) | pull requests #3 to #6 |

The LFM pool rebuilt at source v2.2 is identical to the v2.1 pool it was scored on.

## In progress

The pending items are issues in this repository. In order:

1. **EUNIS photo captions.** Caption download for the EUNIS photo evaluation is running. Then the captions LLM for Gemma and for LFM, then KNN. See the issue "Finish the EUNIS photo caption eval".
2. **EUNIS corpus KNN for Gemma, and the NO pool with Gemma.** See the issue of the same name.
3. **WorldCover, corpus sentences.** Preparation is being rerun after an out-of-memory failure, then LLM and KNN. See the WorldCover corpus issue.
4. **WorldCover, photos.** Not built yet. See the WorldCover photo issue.
5. **Root card.** Add the WorldCover pools and the photo folders, then republish. See the root card issue.

## Design decisions

- Photo evaluation: LLM captions only, from both captioners (Gemma 4 E4B-it and LFM3-VL-2B) on the same photos. Gold is the EUNIS raster pixel under the photo (one class, nodata dropped). Sample: round-robin over H3 cells, seed 42, 100,000 photos. Baseline: most frequent class of the sample. Corpus prompt `zero-shot-v2` and Qwen3.5-9B are unchanged.
- WorldCover: ESA WorldCover v200 (2021), with its own prompt `worldcover-zero-shot-v1` that mirrors the corpus prompt. LLM first; KNN later, with the existing text embeddings only (never image embeddings). Corpus gold is the share of each class over the polygon, every class at 0.1 or more. Photo gold is the pixel under the photo. Pixels are read over HTTP through a VRT on ESA's public bucket, with no tile download.
- The shared environment and the code are deployed to every compute site between jobs, before any WorldCover or photo publish.

## Practical notes

- Each evaluation run has its own root on the home compute site (LFM yes, LFM no, Gemma yes, WorldCover, photos). Roots share one environment and one copy of the code, and keep their own order, queue, results and final.
- An `-a` chained job starts with whatever environment exists when it starts. Rebuild the environment before submitting, because `oarhold` does not stop a job that has already started.
- `make check` thresholds: 100% coverage, CRAP below 6, pylint duplicate-code across tests, vulture, ty, ruff (88 columns), strict mkdocs.
- The evaluation's submission recipes and per-run job details are not kept in this repository. The job scripts in `scripts/g5k/` have their own headers.
