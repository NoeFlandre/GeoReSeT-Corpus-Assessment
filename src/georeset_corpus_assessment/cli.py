"""Command-line entry point. Every command runs inside an OAR job on Grid'5000.

- ``prepare``: build the sentence order and the legend (CPU job, once).
- ``work``: answer queued items on one GPU (worker job).
- ``control``: run the controller loop until every item is done (CPU job).
- ``finalize``: score the results and write the dataset card.
- ``publish``: push results, metrics and card to the Hub in one commit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, hf_hub_download

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.control import Setup, cycle
from georeset_corpus_assessment.controller import dump_memory, load_memory
from georeset_corpus_assessment.engine import max_num_seqs
from georeset_corpus_assessment.g5k import CommandError, Grid
from georeset_corpus_assessment.legend import load_legend
from georeset_corpus_assessment.pipeline import RunConfig
from georeset_corpus_assessment.prepare import (
    LABEL_COLUMNS,
    SENTENCE_COLUMNS,
    build_pool,
    legend_table_from_csv,
    merge_pool_parts,
    select_part,
)
from georeset_corpus_assessment.publish import CardInputs, finalize, operations
from georeset_corpus_assessment.sampling import round_robin
from georeset_corpus_assessment.worker import Limits, WorkerJob, claim_count, work
from georeset_corpus_assessment.worldmap import load_land

CYCLE_SECONDS = 60
STOP_BEFORE_END_MINUTES = 20
IDLE_MINUTES = 10


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    """Parse the command line and dispatch to one command."""
    args = _build_parser().parse_args(argv)
    args.handler(args)
    return 0


def _build_parser() -> argparse.ArgumentParser:  # pragma: no cover
    parser = argparse.ArgumentParser(prog="georeset")
    commands = parser.add_subparsers(required=True)

    prepare_cmd = commands.add_parser("prepare", help="Build the order and legend")
    prepare_cmd.add_argument("--root", type=Path, required=True)
    prepare_cmd.add_argument("--parts", type=int, default=16)
    prepare_cmd.set_defaults(handler=_prepare)

    work_cmd = commands.add_parser("work", help="Answer queued items on one GPU")
    work_cmd.add_argument("--root", type=Path, required=True)
    work_cmd.add_argument("--job", required=True)
    work_cmd.add_argument("--model-dir", type=Path, required=True)
    work_cmd.add_argument("--walltime-minutes", type=int, required=True)
    work_cmd.add_argument("--memory-mib", type=int, required=True)
    work_cmd.add_argument("--gpu", required=True)
    work_cmd.set_defaults(handler=_work)

    control_cmd = commands.add_parser("control", help="Run the controller loop")
    control_cmd.add_argument("--root", type=Path, required=True)
    control_cmd.add_argument("--hours", type=float, required=True)
    control_cmd.set_defaults(handler=_control)

    finalize_cmd = commands.add_parser("finalize", help="Score and write the card")
    finalize_cmd.add_argument("--root", type=Path, required=True)
    finalize_cmd.set_defaults(handler=_finalize)

    publish_cmd = commands.add_parser("publish", help="Upload results to the Hub")
    publish_cmd.add_argument("--root", type=Path, required=True)
    publish_cmd.set_defaults(handler=_publish)
    return parser


def _source_files(prefix: str) -> list[str]:  # pragma: no cover
    files = HfApi().list_repo_files(
        settings.SOURCE_DATASET,
        repo_type="dataset",
        revision=settings.SOURCE_DATASET_REVISION,
    )
    return [
        name for name in files if name.startswith(prefix) and name.endswith(".parquet")
    ]


def _read_source(
    names: list[str], columns: list[str]
) -> pl.DataFrame:  # pragma: no cover
    paths = [
        hf_hub_download(
            settings.SOURCE_DATASET,
            filename=name,
            repo_type="dataset",
            revision=settings.SOURCE_DATASET_REVISION,
        )
        for name in names
    ]
    table = pl.read_parquet(paths, columns=columns)
    for path in paths:
        Path(path).resolve().unlink()
    return table


def _prepare(args: argparse.Namespace) -> None:  # pragma: no cover
    labels = _read_source(_source_files("polygons_labels_shares/"), LABEL_COLUMNS)
    sentence_files = _source_files("data/")
    parts = [
        build_pool(
            _read_source(
                select_part(sentence_files, part, args.parts), SENTENCE_COLUMNS
            ),
            labels,
        )
        for part in range(args.parts)
    ]
    pool = merge_pool_parts(parts)
    order = round_robin(pool, settings.SEED).head(settings.LIMIT)
    args.root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(args.root / "order.parquet")
    (args.root / "pool.json").write_text(json.dumps({"sentences": pool.height}))
    legend_csv = args.root / "eunis_legend_detailed.csv"
    urllib.request.urlretrieve(settings.LEGEND_URL, legend_csv)  # noqa: S310
    legend_table_from_csv(legend_csv).write_parquet(args.root / "legend.parquet")
    print(f"pool {pool.height:,} sentences, order {order.height:,} rows")  # noqa: T201


def _work(args: argparse.Namespace) -> None:  # pragma: no cover
    from georeset_corpus_assessment.engine import VllmEngine  # noqa: PLC0415

    started = time.monotonic()
    engine = VllmEngine(args.model_dir, args.memory_mib)
    job = WorkerJob(
        order=pl.read_parquet(args.root / "order.parquet"),
        legend=load_legend(pl.read_parquet(args.root / "legend.parquet")),
        engine=engine,
        root=args.root,
        job_id=args.job,
        config=RunConfig(
            model_id=settings.MODEL_ID,
            model_revision=settings.MODEL_REVISION,
            dataset_revision=settings.SOURCE_DATASET_REVISION,
            seed=settings.SEED,
            engine=settings.ENGINE,
            gpu=args.gpu,
        ),
        item_size=settings.ITEM_SIZE,
    )
    limits = Limits(
        deadline=started + (args.walltime_minutes - STOP_BEFORE_END_MINUTES) * 60,
        idle_seconds=IDLE_MINUTES * 60,
        claim_count=claim_count(max_num_seqs(args.memory_mib), settings.ITEM_SIZE),
    )
    finished = work(job, limits, time.monotonic, time.sleep, _now)
    print(f"finished items: {finished}")  # noqa: T201


def _now() -> str:  # pragma: no cover
    return datetime.now(tz=UTC).isoformat()


def _run(command: list[str]) -> str:  # pragma: no cover
    try:
        result = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, check=True, timeout=300
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise CommandError(str(error)) from error
    return result.stdout


def _control(args: argparse.Namespace) -> None:  # pragma: no cover
    setup = Setup(
        items=settings.LIMIT // settings.ITEM_SIZE,
        item_size=settings.ITEM_SIZE,
        results=args.root / "results",
        clusters=settings.CLUSTERS,
    )
    setup.results.mkdir(parents=True, exist_ok=True)
    grid = Grid(run=_run)
    memory_file = args.root / "controller.json"
    stop_at = time.monotonic() + args.hours * 3600
    while time.monotonic() < stop_at:
        memory = load_memory(memory_file.read_text() if memory_file.exists() else "")
        report = cycle(grid, setup, memory, datetime.now().astimezone())
        _write_atomic(memory_file, dump_memory(memory))
        _write_atomic(args.root / "status.json", _json(report))
        if report["finished"]:
            _finalize(args)
            _publish(args)
            (args.root / "PUBLISHED").touch()
            return
        time.sleep(CYCLE_SECONDS)


def _json(report: dict[str, object]) -> str:  # pragma: no cover
    return json.dumps(report, indent=1)


def _write_atomic(path: Path, text: str) -> None:  # pragma: no cover
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _finalize(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    pool = json.loads((args.root / "pool.json").read_text())["sentences"]
    inputs = CardInputs(legend, load_land(), pool)
    metrics = finalize(args.root / "results", args.root / "final", inputs)
    print(metrics)  # noqa: T201


def _publish(args: argparse.Namespace) -> None:  # pragma: no cover
    token = (
        os.environ.get("HF_TOKEN") or (Path.home() / ".hf_token").read_text().strip()
    )
    api = HfApi(token=token)
    existing = api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset")
    api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=operations(args.root / "results", args.root / "final", existing),
        commit_message=f"Replace earlier runs with the {settings.LIMIT:,}-sentence run",
    )


if __name__ == "__main__":
    raise SystemExit(main())
