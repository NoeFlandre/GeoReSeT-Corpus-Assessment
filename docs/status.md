# Status and handoff

Where the work stands, what was decided, and what is left. Read this first when you
pick the project up. Updated as work goes on; last update 2026-12-02.

## Ground rules

- All compute runs on Grid'5000, queue `abaca`, never on the laptop or a frontend
  (see the Grid'5000 tutorial the user follows: CPU jobs `-p gpu_count=0`, at most
  about two waiting jobs per cluster, homes under 25 GB, model downloaded once per site).
- The laptop only edits code, deploys with `scripts/g5k/deploy.sh <login>` and uses ssh.
- Checks: `scripts/g5k/check.sh` (make check on abaca). Formatting fixes: a job runs
  `ruff check --fix` and `ruff format` on a copy and the files are copied back.
- Hugging Face Hub: pace every read (one file per request, back off on 429). Polars
  `hf://` glob scans caused a 429 storm once; do not use them.
- Never cancel the user's jobs. Ask the user through the Claude UI when a decision is theirs.
- Commit only when the user asks; never push.

## Done

| Item | Where |
|---|---|
| EUNIS eval, LFM labels, land use yes and no | Hub `landuse-yes/`, `landuse-no/`; roots `~/gr-eval`, `~/gr-eval-no` on Nancy |
| EUNIS eval, Gemma labels, land use yes | Hub `landuse-yes-gemma/` (was `landuse-yes-gemma4-e4b-p2fb4856/`, retired); root `~/gr-eval-gemma` |
| Root card rewritten (results, folders, method, use) and published | `comparison.py`, `scripts/g5k/publish_eunis.sh` |
| Model and revision in every `summary.json` | commit `0c7e2ea` |
| EUNIS raster labelling ported from GeoReSeT-Corpus-Eval at `0f8d706` | `labelling.py`, commit `ca337f5` |
| Refactor (dead `pool.sh`, duplicate tables) | commit `a7ba617` |

The LFM pool rebuilt at source v2.2 is identical to the v2.1 pool it was scored on.

## In progress

### Photo captions, EUNIS (`photos-gemma/`, `photos-lfm/`)

Decisions: LLM only; both captions (Gemma 4 E4B-it and LFM3-VL-2B) on the same photos;
gold = the EUNIS raster pixel under the photo (one class; nodata dropped); corpus
sampler (round-robin over H3 cells, seed 42, 100,000); baseline = most frequent class
of the sample; corpus prompt `zero-shot-v2` unchanged; Qwen3.5-9B unchanged.

State: the photo tables are downloading to `~/gr-photos/compact/` on Nancy
(`~/gr-photos/code/fetch_photos.py`, workers `gr-photos-fetch` forward and
`gr-photos-rev` reverse, resumable, claims in `~/gr-photos/claims/`). The index (536
files) is complete; about 7,000 of 38,700 caption shards were done at the last update.
The EUNIS raster is at `~/gr-photos/raw/eunis/eunis_dominant.tif`.

Next, once the download is complete:

```bash
# on a CPU job, with the shared environment (see run.sh)
georeset prepare-photos --compact ~/gr-photos/compact/captions --index ~/gr-photos/compact/index --raster ~/gr-photos/raw/eunis/eunis_dominant.tif --out ~/gr-photos/prepared
georeset photo-root --prepared ~/gr-photos/prepared --root ~/gr-photos-gemma --captioner gemma --legend ~/gr-eval/legend.parquet --revision <photos dataset sha>
georeset photo-root --prepared ~/gr-photos/prepared --root ~/gr-photos-lfm --captioner lfm --legend ~/gr-eval/legend.parquet --revision <photos dataset sha>
```

Then `prepare.sh llm` (the Qwen model is no longer on Nancy;
it is re-downloaded once), the controller per root (`GR_ROOT=...`), which publishes
the folder when finished.

### WorldCover (separate eval, its own prompt)

Decisions: ESA WorldCover v200 (2021); its own prompt `worldcover-zero-shot-v1`
mirroring the corpus prompt (`prompt.py`, task `worldcover`); LLM only first, KNN
later with the existing text embeddings (never image embeddings); corpus gold = share
of each class over the polygon, every class at 0.1 or more; photo gold = the pixel
under the photo; worldwide samples drawn with the corpus sampler; one eval for the
LFM land-use yes sentences and one for the Gemma ones; the photos too; pixels read
over HTTP through a VRT on ESA's public bucket, no tile download.

State (2026-12-02, 15:30): code done and tested (`worldcover.py`, `prepare-worldcover`,
WorldCover card, task-aware prompt and workers). The packed environment now includes
the `labelling` extra (rasterio, shapely, pyproj). Jobs on Nancy:
`gr-wc-prep-gemma` (7114266) then `gr-wc-prep-lfm` (7114314, chained with `-a`), roots
`~/gr-wc-gemma` and `~/gr-wc-lfm`, logs in each root's `logs/`. Each reads the round's
decisions, the sentences and `polygons/shapes` from the Hub, orders the worldwide yes
pool, labels the first 140,000 polygons through `worldcover.vrt` (ESA's public tiles over
HTTP, 16 processes), keeps the first 100,000 with gold.

Next for each root once prepared:

1. `GR_ROOT=gr-wc-<x> bash gr-eval/code/scripts/g5k/prepare.sh llm` (downloads the Qwen
   model to Nancy again and copies the new environment and the order to every site).
2. Start its controller (`GR_ROOT=gr-wc-<x> ... controller.sh`); it finalizes and
   publishes `worldcover-<x>/` when done.
3. Add the WorldCover folders to the root card (`comparison.py`) and republish.
4. Photos with WorldCover (pixel under each photo, `src.sample`) after the photo tables.

## Open questions

None pending with the user at the last update.
