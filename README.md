# GeoReSeT Corpus Assessment

[![CI](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/actions/workflows/ci.yml?query=branch%3Amain)
[![Release](https://img.shields.io/github/v/release/NoeFlandre/GeoReSeT-Corpus-Assessment)](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/releases)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/GeoReSeT-Corpus-Assessment?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-GeoReSeT--Corpus--Assessment-yellow)](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/GeoReSeT-Corpus-Assessment/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

Measures how much the [GeoReSeT corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) says about the
places it describes. An LLM (Qwen3.5-9B) reads one sentence and names the EUNIS habitat classes of the polygon the
sentence is about; its answers are scored against the EUNIS map at three levels of the hierarchy, on samples of
1,000, 10,000 and 100,000 sentences balanced across H3 cells. The same run on sentences labelled relevant and not
relevant to land use shows whether the corpus' labelling helps.

Results: [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment).
Method and Grid'5000 runbook: [docs/evaluation.md](docs/evaluation.md).

## Usage

Requires [uv](https://docs.astral.sh/uv/). The command is `georeset-assess`:

```bash
uv sync
uv run georeset-assess --help
```

The model runs on GPU nodes of Grid'5000 (`uv sync --extra gpu`); see [docs/evaluation.md](docs/evaluation.md).

## Development

```bash
make sync    # install dependencies
make check   # ruff, pylint duplicates, vulture, ty, pytest at 100% coverage, CRAP < 6, docs
make hero    # redraw the eval pipeline at the top of the card (Node; see tools/hero)
```

Quality requirements and thresholds are in [docs/code-quality.md](docs/code-quality.md).

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## Part of GeoReSeT

GeoReSeT collects, filters and evaluates geolocated text and photos that describe the Earth's surface.
It has three repositories, each with its dataset on the Hugging Face Hub:

| Repository | Dataset | What it does |
|---|---|---|
| [GeoReSeT-Corpus](https://github.com/NoeFlandre/GeoReSeT-Corpus) | [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus) | Builds the corpus: multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance, translated and embedded. |
| [GeoReSeT-geotagged-photos](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos) | [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos) | Recovers geotagged photos and describes each one: embeddings, a landscape score and a caption. |
| [GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment) | [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment) | Evaluates the corpus: how well an LLM recovers the EUNIS habitat classes of a place from its text. |

All heavy computation runs on [Grid'5000](https://www.grid5000.fr).

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").

## License

The code is released under the [MIT License](LICENSE). The dataset has its own license, given on its card on the Hub.
