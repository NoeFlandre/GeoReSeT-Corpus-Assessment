# EUNIS evaluation with Qwen3.5-9B

The model reads one sentence and names the finest-level EUNIS classes of the
polygon it describes. Results roll up to coarser levels. Everything runs on
Grid'5000; the laptop only edits code, deploys with rsync and uses ssh. Checks run
on abaca too (`scripts/g5k/check.sh`).

## Pipeline

1. **Pool** (`georeset-assess prepare --round <round> --landuse yes|no`): English
   sentences (`translation = original`) that the labelling round marks `yes`
   (or `no`), linked to exactly one polygon with an EUNIS label
   (`polygons/eunis/`). Rounds: `lfm25-dspark-p2fb4856` (the default) and
   `gemma4-e4b-p2fb4856`. Source: `NoeFlandre/GeoReSeT-Corpus` at `2d89d7c`
   (v2.2). Gold codes are the classes whose share is at least 0.1. Each sentence
   gets its H3 cell at resolution 5, from its coordinates.
2. **Order** (`round_robin`): seeded round-robin across H3 cells. Every round
   takes one sentence per cell that still has sentences, so any prefix stays
   balanced. The run keeps the first 100,000 positions.
3. **Answer** (`georeset-assess work`): vLLM, greedy, repetition penalty 1.1, the chat
   template's thinking mode off, up to 4,096 new tokens. Prompt `zero-shot-v2`:
   the habitats of the area around the place, one line per class with its full
   EUNIS path, the unnamed map classes described, `NODATA` left out. The answer
   is the last `FINAL:` after any `</think>`.
4. **Score** (`georeset-assess finalize`): micro and macro F1 at levels 1, 2 and 3 on
   the first 1,000, 10,000 and 100,000 positions, against an always-most-frequent
   baseline. A parent class is positive when any of its children is positive.
   The record in `summary.json` names the model and its revision.
5. **Publish** (`georeset-assess publish`): one Hub folder per pool, named after the
   pool and the model that labelled it (`landuse-yes-lfm/`, `landuse-no-lfm/`,
   `landuse-yes-gemma/`; photo and WorldCover runs name their own folder). Each
   folder has `predictions.parquet` (one row per sentence), `metrics.parquet`,
   `summary.json`, the maps, the experiments that ran and the card.
   `georeset-assess publish-comparison --roots <lfm-yes> <lfm-no> [<other-yes>] [--tag vX.Y]`
   adds the root README, the side-by-side comparison and its dataset configs (named
   `<folder>-<experiment>`), in the same commit, removes files of earlier layouts,
   and tags the commit when `--tag` is given.
## Land-use comparison

The same run on the two pools of the default round, and on the yes pool of the
Gemma round, to see whether the labelling changes the downstream scores. Only
the pool differs: the source, model, prompt, sample size and seed are identical.
Each run has its own root on the home site: `~/gr-eval` (LFM yes), `~/gr-eval-no`
(LFM no) and `~/gr-eval-gemma` (Gemma yes). Each root keeps its own order,
queue, results and final. The code, the environment and the model live once in
`~/gr-eval`; the other roots link to them.

The LFM no pool was published without nearest-neighbour results, so the root
README gives it the model experiment only and leaves experiments 2 and 3 out.

Unparseable or truncated answers count as empty predictions, and the reason is
recorded.

## Labelling rounds: the yes pool of each round

Each round picks its own yes pool, with the same rules, seed and sample size, so
only the labeller differs. Gemma's 4,652,060 failed rows (mostly unclosed
thinking) are not in its pool.

| | LFM (`lfm25-dspark-p2fb4856`) | Gemma (`gemma4-e4b-p2fb4856`) |
|---|---|---|
| Yes sentences in the round | 31,942,259 | 34,681,125 |
| Sentences in the pool | 2,031,536 | 2,228,299 |
| Sample | 100,000 | 100,000 |
| Truncated answers in the sample | not recorded | 324 |

Model scores on the 100,000 sample (micro / macro F1):

| Level | LFM yes | Gemma yes | LFM baseline | Gemma baseline |
|---|---|---|---|---|
| 1 | 0.354 / 0.207 | 0.351 / 0.206 | 0.320 / 0.041 | 0.318 / 0.041 |
| 3 | 0.201 / 0.015 | 0.194 / 0.015 | 0.304 / 0.003 | 0.302 / 0.003 |

The two rounds score within 0.01 of each other at both levels.

The LFM pool was rebuilt at v2.2 and is identical to the v2.1 pool it was scored
on: same ids, polygons and gold codes.
## Pinned inputs

All in `settings.py`: source dataset revision `2d89d7c` (v2.2), model
`Qwen/Qwen3.5-9B` at `c202236` (bfloat16), `vllm==0.34.0` (locked in `uv.lock`,
extra `gpu`), seed 42.

Prompt and model were chosen on the first 1,000 sentences. Micro F1 at level
3: LFM3-1.7B with prompt v1 0.097, with v2 0.160; Qwen3.5-9B with v2 0.159,
but 0.352 at level 1 against 0.220. Gemma 4 26B-A4B with v2 scored close to
Qwen (0.331 at level 1) and needs 80 GB GPUs.
## Work distribution

The 100,000 positions form 400 items of 250 consecutive sentences. Each site
has `~/gr-eval` with the code, the order, the legend, a queue and the logs:

```
queue/item-NNNNN            waiting for a worker of this site
claimed/<job>/item-NNNNN    taken by one worker (atomic rename)
outbox/item-NNNNN.parquet   finished, written under a temporary name first
```

The controller (`scripts/g5k/controller.sh`, an abaca CPU job on Nancy) runs
one cycle a minute. It collects every outbox into `~/gr-eval/results` on Nancy,
returns the claims of dead jobs to the queue, pulls queued items back from
sites with no running worker, keeps about twelve items queued per running worker,
and submits one-GPU abaca workers: at most two waiting per cluster, at most 60
jobs, and no more than the remaining items need. A cluster whose workers fail
twice in a row is blocked for two hours. When every item is collected it scores,
writes the card and publishes, then cancels its successor job.

Each site's `~/gr-eval` holds the packed environment and the model (about 22 GB,
under the 25 GB quota; Nancy's copy was removed after the Gemma run), so a worker (`scripts/g5k/worker.sh`) copies both from its own
site to node-local storage, with no traffic between sites. It claims enough items for about twice the engine's
batch, stops claiming 20 minutes before its walltime, and leaves after ten
idle minutes.

## Runbook

```bash
# Laptop: copy the working tree to every site
scripts/g5k/deploy.sh <login>

# Nancy frontend: the default round's environment, pool and order; `llm` adds
# the model and the copies to every site (each step is skipped when current)
oarsub -q abaca -p gpu_count=0 -l core=16,walltime=4:00 -n gr-prep \
  -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
  "bash gr-eval/code/scripts/g5k/prepare.sh llm"

# Nancy frontend: start the controller once; it keeps one successor queued
oarsub -q abaca -p gpu_count=0 -l core=2,walltime=6:00 -n gr-ctl \
  -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
  "bash gr-eval/code/scripts/g5k/controller.sh"

# Nancy frontend: another labelling round gets its own root, the same way
mkdir -p gr-eval-gemma/logs
oarsub -q abaca -p gpu_count=0 -l core=16,walltime=4:00 -n gr-prep-gemma \
  -O gr-eval-gemma/logs/%jobid%.out -E gr-eval-gemma/logs/%jobid%.err \
  "GR_ROOT=gr-eval-gemma ROUND=gemma4-e4b-p2fb4856 bash gr-eval/code/scripts/g5k/prepare.sh llm"
oarsub -q abaca -p gpu_count=0 -l core=2,walltime=6:00 -n gr-ctl-gr-eval-gemma \
  -O gr-eval-gemma/logs/%jobid%.out -E gr-eval-gemma/logs/%jobid%.err \
  "GR_ROOT=gr-eval-gemma bash gr-eval/code/scripts/g5k/controller.sh"

# Nancy frontend: the checks (lint, types, tests, CRAP, strict docs) on abaca
oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:40 -n gr-check \
  -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
  "bash gr-eval/code/scripts/g5k/check.sh"

# Laptop: watch progress (use gr-eval-gemma/status.json for another root)
ssh -t -J <login>@access.grid5000.fr <login>@nancy.grid5000.fr \
  'watch -n 60 "PYTHONPATH=gr-eval/code/src python3 -m georeset_corpus_assessment.status gr-eval/status.json"'
```

The publish step reads the write token from `~/.hf_token` on Nancy (mode 600).
Only the abaca queue is used, so the daytime rules of the default queue do not
apply. Check `usagepolicycheck -t` from time to time.
## Nearest-neighbour test

A second test of the corpus, with no language model. Each sentence's H3 cell
has a resolution-2 parent (about 87,000 km²); a seeded 20% of those parents
are test regions. Test sentences are the 100,000 LLM-eval sentences inside
test regions; neighbours are every pool sentence outside them, minus any
sentence whose text also appears in test. Vectors are the corpus's own
`harrier-oss-v1-0.6b` embeddings, so nothing is embedded again. A test
sentence takes every class held by at least half of its k nearest neighbours
(cosine), or the most held class, for k in 1, 5, 10, 25 and 50; scoring is the
same as for the LLM.

```bash
# Nancy frontend, one job after the other (each appends --root gr-eval)
oarsub -q abaca -p gpu_count=0 -l core=16,walltime=3:00 -n gr-knn-vectors \
  -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
  "bash gr-eval/code/scripts/g5k/run.sh knn-vectors"
oarsub -q abaca -l gpu=1,walltime=0:30 -n gr-knn \
  -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
  "bash gr-eval/code/scripts/g5k/run.sh knn"
```

## Nearest neighbours per place

Experiment 3 repeats the same split and vote per place: a place is one polygon,
its vector the re-normalised mean of all its sentences' vectors. Test places are
the polygons of experiment 2's test sentences, rebuilt from every pool sentence
they have in the test regions; neighbour places come from the other regions,
and a test polygon is never a neighbour. Scores are given for all places and by
sentences per place (1, 2–4, 5–19, 20+), for every k.

```bash
oarsub -q abaca -l gpu=1,walltime=0:30 -n gr-knn-places \
  -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
  "bash gr-eval/code/scripts/g5k/run.sh knn-places"
```

`finalize` and `publish` (also through `run.sh`) add a section, the files and,
for experiment 2, the split map, for each of `gr-eval/knn` and
`gr-eval/knn_places` that exists.
