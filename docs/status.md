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

State: `worldcover.py` (legend, VRT, gold rule) and the task-aware prompt are written
and tested; still to build:

1. `prepare-worldcover --round <round>`: the yes sentences of the round, worldwide
   (no EUNIS filter), one polygon each, H3 cells, round-robin order; label an
   oversampled head with WorldCover (polygon geometries from the corpus
   `polygons/shapes`), drop those without gold, keep the first 100,000; write the
   root with `task: worldcover`, the WorldCover legend and folder `worldcover-<labeller>`.
2. A WorldCover card (one level, no EUNIS tree) and its folders on the root card.
3. Photos with WorldCover: the pixel under each photo (`src.sample`, not a full read).
4. Runs on abaca, then publish.

## Open questions

None pending with the user at the last update.
