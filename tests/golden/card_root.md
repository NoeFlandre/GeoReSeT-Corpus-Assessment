---
license: other
pretty_name: GeoReSeT Corpus Assessment
task_categories:
- text-classification
language:
- en
tags:
- eunis
- habitat
- land-cover
- openstreetmap
- llm-evaluation
configs:
- config_name: eunis-sentences-yes-lfm-predictions
  data_files: eunis/sentences/yes/lfm/predictions.parquet
  default: true
- config_name: eunis-sentences-yes-lfm-metrics
  data_files: eunis/sentences/yes/lfm/metrics.parquet
- config_name: eunis-sentences-yes-lfm-knn-predictions
  data_files: eunis/sentences/yes/lfm/knn/predictions.parquet
- config_name: eunis-sentences-yes-lfm-knn-neighbours
  data_files: eunis/sentences/yes/lfm/knn/neighbours.parquet
- config_name: eunis-sentences-yes-lfm-knn-metrics
  data_files: eunis/sentences/yes/lfm/knn/metrics.parquet
- config_name: eunis-sentences-yes-lfm-places-predictions
  data_files: eunis/sentences/yes/lfm/knn_places/predictions.parquet
- config_name: eunis-sentences-yes-lfm-places-metrics
  data_files: eunis/sentences/yes/lfm/knn_places/metrics.parquet
- config_name: eunis-sentences-no-lfm-predictions
  data_files: eunis/sentences/no/lfm/predictions.parquet
- config_name: eunis-sentences-no-lfm-metrics
  data_files: eunis/sentences/no/lfm/metrics.parquet
- config_name: eunis-sentences-no-lfm-knn-predictions
  data_files: eunis/sentences/no/lfm/knn/predictions.parquet
- config_name: eunis-sentences-no-lfm-knn-neighbours
  data_files: eunis/sentences/no/lfm/knn/neighbours.parquet
- config_name: eunis-sentences-no-lfm-knn-metrics
  data_files: eunis/sentences/no/lfm/knn/metrics.parquet
- config_name: eunis-sentences-no-lfm-places-predictions
  data_files: eunis/sentences/no/lfm/knn_places/predictions.parquet
- config_name: eunis-sentences-no-lfm-places-metrics
  data_files: eunis/sentences/no/lfm/knn_places/metrics.parquet
- config_name: eunis-sentences-yes-gemma-predictions
  data_files: eunis/sentences/yes/gemma/predictions.parquet
- config_name: eunis-sentences-yes-gemma-metrics
  data_files: eunis/sentences/yes/gemma/metrics.parquet
- config_name: eunis-sentences-yes-gemma-knn-predictions
  data_files: eunis/sentences/yes/gemma/knn/predictions.parquet
- config_name: eunis-sentences-yes-gemma-knn-neighbours
  data_files: eunis/sentences/yes/gemma/knn/neighbours.parquet
- config_name: eunis-sentences-yes-gemma-knn-metrics
  data_files: eunis/sentences/yes/gemma/knn/metrics.parquet
- config_name: eunis-sentences-yes-gemma-places-predictions
  data_files: eunis/sentences/yes/gemma/knn_places/predictions.parquet
- config_name: eunis-sentences-yes-gemma-places-metrics
  data_files: eunis/sentences/yes/gemma/knn_places/metrics.parquet
- config_name: eunis-sentences-no-gemma-predictions
  data_files: eunis/sentences/no/gemma/predictions.parquet
- config_name: eunis-sentences-no-gemma-metrics
  data_files: eunis/sentences/no/gemma/metrics.parquet
- config_name: eunis-sentences-no-gemma-knn-predictions
  data_files: eunis/sentences/no/gemma/knn/predictions.parquet
- config_name: eunis-sentences-no-gemma-knn-neighbours
  data_files: eunis/sentences/no/gemma/knn/neighbours.parquet
- config_name: eunis-sentences-no-gemma-knn-metrics
  data_files: eunis/sentences/no/gemma/knn/metrics.parquet
- config_name: eunis-sentences-no-gemma-places-predictions
  data_files: eunis/sentences/no/gemma/knn_places/predictions.parquet
- config_name: eunis-sentences-no-gemma-places-metrics
  data_files: eunis/sentences/no/gemma/knn_places/metrics.parquet
- config_name: worldcover-sentences-yes-lfm-predictions
  data_files: worldcover/sentences/yes/lfm/predictions.parquet
- config_name: worldcover-sentences-yes-lfm-metrics
  data_files: worldcover/sentences/yes/lfm/metrics.parquet
- config_name: eunis-photos-lfm-predictions
  data_files: eunis/photos/lfm/predictions.parquet
- config_name: eunis-photos-lfm-metrics
  data_files: eunis/photos/lfm/metrics.parquet
- config_name: eunis-photos-lfm-knn-predictions
  data_files: eunis/photos/lfm/knn/predictions.parquet
- config_name: eunis-photos-lfm-knn-neighbours
  data_files: eunis/photos/lfm/knn/neighbours.parquet
- config_name: eunis-photos-lfm-knn-metrics
  data_files: eunis/photos/lfm/knn/metrics.parquet
---

# GeoReSeT Corpus Assessment

![The eval: corpus sentences and photo captions go to a predictor (LLM or nearest neighbours) and to the land-cover map at their place (EUNIS or WorldCover); F1 with 95% intervals compares the two, per source, place, label and language.](assets/pipeline.png)

> Can a language model tell what the land looks like from one sentence, or one photo caption, about a place? 18 graded answers from 6 runs, scored against two land-cover maps.

## Table of contents

- [What is it?](#what-is-it)
- [At a glance](#at-a-glance)
- [What is being released](#what-is-being-released)
- [How to use it](#how-to-use-it)
- [How the evaluation works](#how-the-evaluation-works)
- [Results](#results)
- [Maps](#maps)
- [Data fields](#data-fields)
- [Limitations](#limitations)
- [Licence](#licence)
- [Citation](#citation)

## What is it?

[GeoReSeT](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) collects texts tied to places on Earth: sentences from OpenStreetMap and the web, each linked to the polygon it describes, and captions written by vision models for [geotagged photos](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos). This dataset measures how much those texts say about the land around the place.

A fixed language model, [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), reads one text and names the land classes it thinks the place has. Its answer is scored against an independent land-cover map:

- the [EUNIS habitat map](https://zenodo.org/records/16985100) for Europe, a three-level tree of habitats;
- [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) for the whole world, 11 land-cover classes at 10 m.

A second method needs no language model at all: each text takes the classes of its nearest neighbours in embedding space, from other parts of the world.

The texts come in pools. Corpus sentences are split by a labelling model into those that describe land use (`yes`) and those that do not (`no`), so the evals also show whether that label picks the informative sentences. Photo captions come from two captioning models on the same photos.

## At a glance

Micro and macro F1 at level 1 of the best pool of each eval, against a baseline that always answers the most common true class. F1 goes from 0 to 1; higher is better.

| Eval | Pools | Best pool | Micro F1 | Macro F1 | Baseline micro F1 | Baseline macro F1 |
|---|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences | 4 | LFM2.5-2.6B, describes land use | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| EUNIS habitats, photo captions | 1 | LFM3-VL-2B captions | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| WorldCover land cover, corpus sentences | 1 | LFM2.5-2.6B, describes land use | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## What is being released

One folder per run. Each holds the model's answer for every text (`predictions.parquet`), the scores (`metrics.parquet`), the run's record (`summary.json`), its maps (`assets/`) and its own card with the full detail. Runs with nearest neighbours add `knn/` (per text) and `knn_places/` (per place).

| Folder | Eval | Texts | In the pool | Labelled or captioned by |
|---|---|---|---|---|
| [`eunis/sentences/yes/lfm/`](eunis/sentences/yes/lfm/README.md) | EUNIS habitats, corpus sentences | describes land use | 10 | LFM2.5-2.6B |
| [`eunis/sentences/no/lfm/`](eunis/sentences/no/lfm/README.md) | EUNIS habitats, corpus sentences | does not | 20 | LFM2.5-2.6B |
| [`eunis/sentences/yes/gemma/`](eunis/sentences/yes/gemma/README.md) | EUNIS habitats, corpus sentences | describes land use | 30 | Gemma 4 E4B-it |
| [`eunis/sentences/no/gemma/`](eunis/sentences/no/gemma/README.md) | EUNIS habitats, corpus sentences | does not | 35 | Gemma 4 E4B-it |
| [`worldcover/sentences/yes/lfm/`](worldcover/sentences/yes/lfm/README.md) | WorldCover land cover, corpus sentences | describes land use | 10 | LFM2.5-2.6B |
| [`eunis/photos/lfm/`](eunis/photos/lfm/README.md) | EUNIS habitats, photo captions | photo captions | 10 | LFM3-VL-2B |

## How to use it

Every file is a dataset config named after its folder and file: `<folder>-predictions`, `<folder>-metrics`, and for nearest neighbours `<folder>-knn-predictions`, `<folder>-knn-neighbours`, `<folder>-knn-metrics`, `<folder>-places-predictions` and `<folder>-places-metrics`.

```python
from datasets import load_dataset

answers = load_dataset("NoeFlandre/GeoReSeT-Corpus-Assessment", "eunis-sentences-yes-lfm-predictions", split="train")
```

To read many files, download the repository once and read it locally:

```python
import polars as pl
from huggingface_hub import snapshot_download

root = snapshot_download("NoeFlandre/GeoReSeT-Corpus-Assessment", repo_type="dataset", allow_patterns=["*/metrics.parquet", "*/summary.json"])
metrics = pl.read_parquet(f"{root}/eunis/sentences/yes/lfm/metrics.parquet")
```

Rows are in sampling order, so the first 1,000 or 10,000 rows of a predictions file are a fair, evenly spread smaller sample. Their scores are in `metrics.parquet`.

## How the evaluation works

### The two maps

- **EUNIS habitats (Europe).** The [EUNIS habitat map](https://zenodo.org/records/16985100) gives each pixel a habitat from a three-level tree: level 1 has broad groups such as forest or grassland, level 3 has detailed habitats. Answers use the most detailed classes and are scored at all three levels: at level 1, a detailed class counts as its broad group.
- **ESA WorldCover 2021 (world).** [WorldCover](https://esa-worldcover.org/en/data-access) has 11 classes at 10 m: tree cover, shrubland, grassland, cropland, built-up, bare or sparse vegetation, snow and ice, permanent water bodies, herbaceous wetland, mangroves, moss and lichen. One level, no tree.

### The texts

- **Corpus sentences.** From [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) at revision `2d89d7c`: English sentences linked to exactly one OpenStreetMap polygon that has a class on the map. A labelling model (LFM2.5-2.6B or Gemma 4 E4B-it) marked each sentence as describing land use or not; the two answers make the `yes` and `no` pools.
- **Photo captions.** From [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) at revision `67fb36d`: photos whose captions by both captioners (Gemma 4 E4B-it and LFM3-VL-2B) finished within the token budget and that have a classified pixel under them. Both captioners describe the same photos.

### The truth

- **A sentence:** every class that covers at least 10% of its place's polygon on the map.
- **A photo:** the single class of the map's pixel under the photo. Nodata pixels are dropped.

### The sample

Each text gets its H3 cell (resolution 5, about 250 km²). Cells take turns in a fixed random order (seed 42): one text from every cell, then a second from every cell, and so on. The first 100,000 texts of each pool are kept, so the sample spreads over the map instead of piling up where texts are dense.

### The model

[`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) at revision `c202236`, bfloat16, served with `vllm==0.34.0`. Zero-shot: the prompt holds the full class list and no examples (`zero-shot-v2` for EUNIS, `worldcover-zero-shot-v1` for WorldCover). Greedy decoding, repetition penalty 1.1, up to 4,096 new tokens, thinking mode off. The model reasons briefly and ends with a `FINAL:` line; names outside the list are dropped, and an answer without that line, or cut at the token limit, counts as empty. The exact prompt is in each EUNIS folder's card.

### The scores

- **Micro F1** pools every answer, so common classes weigh most. **Macro F1** scores each class on its own and averages them, so rare classes count as much as common ones.
- **Baseline:** always answer the most common true class of the sample. It is strong on micro F1 where one class dominates, and near zero on macro F1.
- **Intervals:** each score is followed by its 95% bootstrap interval in brackets (1,000 resamples of the texts with replacement, fixed seed). Two scores whose intervals overlap are not told apart.

### Nearest neighbours

No language model: a test text takes the classes of its k most similar texts **from other regions** (k in 1, 5, 10, 25, 50).

- **Regions:** H3 hexagons of resolution 2; 20% of them, picked at random, hold the test texts, the rest the neighbours. Texts that also appear in the test are removed from the neighbours.
- **Similarity:** cosine between the corpus's own sentence embeddings, [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b).
- **Vote:** a class is predicted when at least 50% of the k neighbours have it; if none does, the most frequent one is.
- **Per place:** the same, with one vector per polygon, the mean of its sentences' vectors.

## Results

### EUNIS habitats, corpus sentences

| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 | Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |
|---|---|---|---|---|---|---|---|
| LFM2.5-2.6B, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |
| LFM2.5-2.6B, does not | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |
| Gemma 4 E4B-it, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |
| Gemma 4 E4B-it, does not | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Nearest neighbours per place, k=1 | 0.110 | 0.210 | 0.310 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

### EUNIS habitats, photo captions

| Pool | Method | Micro F1, L1 | Micro F1, L2 | Micro F1, L3 | Macro F1, L1 | Macro F1, L2 | Macro F1, L3 |
|---|---|---|---|---|---|---|---|
| LFM3-VL-2B captions | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
|  | Nearest neighbours, k=1 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |
|  | Baseline on the neighbour test | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |

### WorldCover land cover, corpus sentences

| Pool | Method | Micro F1 | Macro F1 |
|---|---|---|---|
| LFM2.5-2.6B, describes land use | Language model | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] |
|  | Baseline: most common class | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

### Does the land-use label matter?

F1 at level 1 of the same model on the sentences a labeller marked as describing land use (`yes`), and on the others (`no`). A positive difference means the label picks sentences that say more about the land. The difference is clear only where the two intervals do not overlap.

| Eval | Labeller | Micro F1, yes | Micro F1, no | Difference | Macro F1, yes | Macro F1, no | Difference |
|---|---|---|---|---|---|---|---|
| EUNIS habitats, corpus sentences | LFM2.5-2.6B | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 |
| EUNIS habitats, corpus sentences | Gemma 4 E4B-it | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | +0.000 |

## Pending

Runs that are not published yet. This card is updated as they land.

- A run still to come

## Maps

Where each sample was drawn from: the texts per H3 cell, the places (polygons) the sentences are about, and, for nearest neighbours, the neighbour and test regions.

### EUNIS habitats, corpus sentences: LFM2.5-2.6B, describes land use

![Where the sample is: texts per H3 cell](eunis/sentences/yes/lfm/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/yes/lfm/assets/knn_split.png)

### EUNIS habitats, corpus sentences: LFM2.5-2.6B, does not

![Where the sample is: texts per H3 cell](eunis/sentences/no/lfm/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/no/lfm/assets/knn_split.png)

### EUNIS habitats, corpus sentences: Gemma 4 E4B-it, describes land use

![Where the sample is: texts per H3 cell](eunis/sentences/yes/gemma/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/yes/gemma/assets/knn_split.png)

### EUNIS habitats, corpus sentences: Gemma 4 E4B-it, does not

![Where the sample is: texts per H3 cell](eunis/sentences/no/gemma/assets/worldmap.png)
![Neighbour and test regions](eunis/sentences/no/gemma/assets/knn_split.png)

### WorldCover land cover, corpus sentences: LFM2.5-2.6B, describes land use

![Where the sample is: texts per H3 cell](worldcover/sentences/yes/lfm/assets/worldmap.png)

### EUNIS habitats, photo captions: LFM3-VL-2B captions

![Where the sample is: texts per H3 cell](eunis/photos/lfm/assets/worldmap.png)
![The places (polygons) of the sample](eunis/photos/lfm/assets/polygons.png)
![Neighbour and test regions](eunis/photos/lfm/assets/knn_split.png)

## Data fields

Every `predictions.parquet` has one row per text, in sampling order. For photos, `text` is the caption and `polygon_id` the photo id; the gold codes are the map's codes of the task.

| Column | Meaning |
|---|---|
| `id` | Sentence id in the source corpus |
| `text` | The sentence given to the model |
| `region` | Region of the source corpus |
| `polygon_id` | OpenStreetMap polygon the sentence describes |
| `cell` | H3 cell (resolution 5) used for sampling |
| `lat` | Latitude of the place |
| `lon` | Longitude of the place |
| `round` | Sampling round of the sentence in its cell |
| `position` | Position in the sampling order (0 to 99,999) |
| `gold_codes` | True classes, as EUNIS map codes |
| `gold_identifiers` | True classes, as EUNIS identifiers |
| `raw_output` | Full model answer |
| `finish_reason` | `stop` (answer ended) or `length` (cut at the token limit) |
| `predicted` | Classes the model named that exist in the list |
| `invalid` | Names the model gave that are not in the list |
| `parse_error` | Empty, `truncated` or `no_final_line` |
| `prompt_version`, `model_id`, `model_revision`, `dataset_revision`, `seed`, `engine`, `gpu`, `created_at` | Run details: prompt, model, source, seed, engine, GPU, time |

## Limitations

- **The truth is a model too.** Both maps are classifications of satellite data, with their own errors. A sentence about a hotel may sit in a forest polygon, and the pixel under a photo is not always what the camera saw.
- **A polygon is not a sentence.** The truth covers the whole polygon, while a sentence may speak of one building in it.
- **One model, one prompt.** No examples, no tuning and no second reader. Other models or prompts may score differently.
- **English only, uneven coverage.** OpenStreetMap, the web and photo sites cover some places far better than others; the sample spreads over the map but cannot add texts where there are none.
- **Nearest-neighbour k.** The results show the k with the best per-text micro F1 at level 1, chosen on the test set; each folder's card lists every k.

## Licence

The results and code are released for research. The texts inside the predictions keep their own licences: OpenStreetMap data is under ODbL 1.0, web sentences under their sources' licences (CC BY-SA 4.0 and others), as listed in the [corpus card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus). Photo captions describe photos whose licences are in the [photo dataset card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos). The code is MIT: [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment).

## Citation

```bibtex
@misc{flandre2026georesetassessment,
  author       = {Flandre, No{\'e}},
  title        = {GeoReSeT Corpus Assessment},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment}}
}
```
