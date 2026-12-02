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

Revision pin: the photos repo renumbered its shard files on 2026-12-02 (`renumber:`
commits on the Hub, old names deleted at the end). The fetchers must read every file at
`revision=67fb36de102a1f0c49e1a011dafeb5fde3a30795`, the last commit before the renumber
(`settings.PHOTO_DATASET_REVISION`), so the old names stay valid. `captions_of` keeps one
row per photo in case a shard was fetched under two names.

Next, once the download is complete:

```bash
# on a CPU job, with the shared environment (see run.sh)
georeset prepare-photos --compact ~/gr-photos/compact/captions --index ~/gr-photos/compact/index --raster ~/gr-photos/raw/eunis/eunis_dominant.tif --out ~/gr-photos/prepared
georeset photo-root --prepared ~/gr-photos/prepared --root ~/gr-photos-gemma --captioner gemma --legend ~/gr-eval/legend.parquet
georeset photo-root --prepared ~/gr-photos/prepared --root ~/gr-photos-lfm --captioner lfm --legend ~/gr-eval/legend.parquet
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

## Remaining work, in order

1. **WorldCover, corpus sentences** (jobs running at handoff): check
   `~/gr-wc-gemma/logs/7114266.*` and `~/gr-wc-lfm/logs/7114314.*`. Each must print
   `pool ..., labelled ..., order 100,000` and leave `order.parquet`, `pool.parquet`,
   `legend.parquet` (WorldCover), `variant.json` (`task: worldcover`,
   `folder: worldcover-<x>`) and `worldcover.vrt` in its root. If labelling over HTTP is
   too slow, raise `--workers` or lower `--oversample`. Then run the LLM (step list above).
2. **Photos, EUNIS**: when `~/gr-photos/compact/captions` holds every caption shard
   (about 38,700; check `progress*.json` for failures and rerun
   `~/gr-photos/code/fetch-job.sh` / `fetch-reverse.sh` to pick up any missing shard),
   run `prepare-photos` then `photo-root` for gemma and lfm (commands above), then
   `prepare.sh llm` and a controller per root (`GR_ROOT=gr-photos-gemma`, `gr-photos-lfm`).
   `photo-root` records `settings.PHOTO_DATASET_REVISION` (`67fb36d`) by default; do not
   replace it with the current `main` sha.
3. **Photos, WorldCover**: not built. Same photo sample design but worldwide and gold
   = the WorldCover pixel under each photo: add a point lookup that uses `src.sample`
   on `worldcover.vrt` (never `src.read(1)` on the global VRT), a `photo-root`
   variant with `task: worldcover`, folders `worldcover-photos-gemma/` and
   `worldcover-photos-lfm/` (add the prefix to `_is_legacy` in `publish.py`).
4. **Root card**: add the WorldCover pools and the photo folders to
   `comparison.render_comparison` (results and folders tables, configs), then
   `scripts/g5k/publish_eunis.sh` (extend `compare.sh --roots`) to republish.
5. **KNN for WorldCover**: later, with the existing text embeddings only (corpus harrier
   vectors; caption embeddings for photos), never the SigLIP image embeddings.
6. **Clean up Nancy** at the end (the user allows being over the 25 GB soft quota until
   then): `~/gr-photos/hub-cache`, `~/gr-photos/claims`, `~/gr-photos/format`,
   `~/gr-eval-no-check`, `~/gr-eval-check`, scratch scripts in the home
   (`~/gr-eval-no-check.sh`) and `~/gr-eval-gemma/*-job.sh`; keep result roots.
7. Commit and push each step (the user asked for commit and push).

## Practical notes

- Scripts on Nancy outside the repo: `~/gr-photos/code/fetch_photos.py`,
  `fetch-job.sh`, `fetch-reverse.sh`, `format-job.sh` (ruff fix and format on G5K, then
  copy `~/gr-photos/format/{src,tests,scripts}` back to the repo), `lock-job.sh`
  (resolve `uv.lock` on G5K); `~/gr-eval-gemma/test-job.sh`, `render-job.sh`.
- The shared environment is `~/gr-eval/env` (extras `gpu` and `labelling`); every root
  uses it and `~/gr-eval/code` (`scripts/g5k/common.sh`). Other sites get the new
  environment only on the next `prepare.sh llm`.
- The Qwen model was deleted from Nancy's home to save quota; `prepare.sh llm`
  downloads it again (other sites still have it).
- An `-a` chained job starts with whatever environment exists when it starts; rebuild
  the environment before submitting. `oarhold` does not stop a job already starting.
- A session cron (Claude) checked the photo eval hourly; it dies with the session.
- `make check` thresholds: 100% coverage, CRAP < 6 (radon counts comprehensions),
  pylint duplicate-code across tests, vulture, ty, ruff (88 columns), strict mkdocs.

## Open questions

None pending with the user at the last update.
