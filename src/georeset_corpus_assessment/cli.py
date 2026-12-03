"""Command-line entry point. Every command runs inside an OAR job on Grid'5000.

- ``prepare``: build the pool, the sentence order and the legend (CPU job, once).
- ``work``: answer queued items on one GPU (worker job).
- ``control``: run the controller loop until every item is done (CPU job).
- ``knn-vectors``: keep the corpus embeddings of the pool sentences (CPU job).
- ``sample-shapes``: keep the polygons of the sample, for the map of places (CPU job).
- ``knn-embed``: embed the pool sentences the corpus has no vector for (GPU job).
- ``knn``: experiment 2, split by region, search neighbours on one GPU, vote and score.
- ``knn-places``: experiment 3, the same per place (all its sentences pooled).
- ``fetch``: download a pool's published answers, to rebuild its card from them.
- ``finalize``: score the results, slice them by source and write the dataset card.
- ``publish``: push the answers, metrics and card to the Hub in one commit.
- ``publish-comparison``: push every pool and the root card, then tag the release.
- ``refresh-card``: rebuild the root card from the pools already on the Hub.
- ``breakdowns``: add the per-source and gold tables to the published pools that lack
  them, in one commit (CPU job).
- ``quality score``: sample one dataset and score it with GlotLID (CPU job).
- ``quality report``: summary table and boxplots of the scores (CPU job).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    hf_hub_download,
    snapshot_download,
)

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import (
    BY_SOURCE,
    breakdown,
    folders_without_breakdown,
    photo_sources,
    read_answers,
    read_breakdown,
    write_breakdown,
)
from georeset_corpus_assessment.card import KnnResults, PlaceResults
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.control import Setup, cycle
from georeset_corpus_assessment.controller import dump_memory, load_memory
from georeset_corpus_assessment.engine import max_num_seqs
from georeset_corpus_assessment.g5k import CommandError, Grid, home_relative
from georeset_corpus_assessment.hub import with_backoff
from georeset_corpus_assessment.knn import (
    TEST_SHARE,
    Sets,
    build_sets,
    choose_test_area,
    fill_by_text,
    run_knn,
    vectors_by_key,
    with_parent,
)
from georeset_corpus_assessment.legend import Legend, load_legend
from georeset_corpus_assessment.photos import (
    CAPTIONERS,
    captions_of,
    eligible_pool,
    for_captioner,
    gold_codes_of,
    keyed_photos,
    labelled_head,
    paired_photos,
    sampled_order,
    stored_index,
    texts_of,
)
from georeset_corpus_assessment.pipeline import RunConfig
from georeset_corpus_assessment.places import run_places
from georeset_corpus_assessment.pool import add_cells, landuse_ids, select_sentences
from georeset_corpus_assessment.prepare import (
    DECISION_COLUMNS,
    LABEL_COLUMNS,
    SENTENCE_COLUMNS,
    build_pool,
    legend_table_from_csv,
    select_part,
)
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    PLACES_DIR,
    POLYGON_MAP,
    PREDICTIONS,
    CardInputs,
    comparison_operations,
    finalize,
    legacy_deletions,
    operations,
    redraw_operations,
    worldcover_folder,
)
from georeset_corpus_assessment.quality_hub import (
    DATASETS,
    publish_quality_card,
    report_scores,
    score_dataset,
)
from georeset_corpus_assessment.record import RunRecord, write_record
from georeset_corpus_assessment.root_card import publish_root_card
from georeset_corpus_assessment.sampling import round_robin
from georeset_corpus_assessment.scoring import Summary
from georeset_corpus_assessment.search import GpuNearest
from georeset_corpus_assessment.worker import Limits, WorkerJob, claim_count, work
from georeset_corpus_assessment.worldcover import (
    label_points,
    label_wkb,
    tile_corner,
    tile_keys,
    tile_url,
    vrt,
)
from georeset_corpus_assessment.worldcover import legend_table as worldcover_legend
from georeset_corpus_assessment.worldcover import with_gold as with_worldcover_gold
from georeset_corpus_assessment.worldmap import load_land

if TYPE_CHECKING:
    from collections.abc import Callable

CYCLE_SECONDS = 60
SHAPES_FILE = "shapes.parquet"
# Each sentence's corpus source, looked up once per run root.
SOURCES_FILE = "sources.parquet"
POOL_COLUMNS = ["id", "text", "cell", "polygon_id", "gold_codes"]
STOP_BEFORE_END_MINUTES = 20
IDLE_MINUTES = 10


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and dispatch to one command."""
    args = _build_parser().parse_args(argv)
    args.handler(args)
    return 0


def _command(
    commands: argparse._SubParsersAction,
    name: str,
    help_text: str,
    handler: Callable[[argparse.Namespace], None],
    *,
    root: bool = True,
) -> argparse.ArgumentParser:
    """Add one command and its handler; most commands work on a run ``--root``."""
    command = commands.add_parser(name, help=help_text)
    if root:
        command.add_argument("--root", type=Path, required=True)
    command.set_defaults(handler=handler)
    return command


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="georeset-assess")
    commands = parser.add_subparsers(required=True)
    _add_prepare_commands(commands)
    _add_run_commands(commands)
    _add_knn_commands(commands)
    _add_publish_commands(commands)
    _add_quality_commands(commands)
    return parser


def _add_prepare_commands(commands: argparse._SubParsersAction) -> None:
    rounds = tuple(settings.LABELLING_ROUNDS)
    worldcover = _command(
        commands, "prepare-worldcover", "WorldCover pool", _prepare_worldcover
    )
    worldcover.add_argument("--parts", type=int, default=16)
    worldcover.add_argument("--workers", type=int, default=16)
    worldcover.add_argument("--oversample", type=int, default=140_000)
    worldcover.add_argument("--round", choices=rounds, required=True)
    worldcover.add_argument("--landuse", choices=("yes", "no"), default="yes")

    prepare = _command(commands, "prepare", "Build the order and legend", _prepare)
    prepare.add_argument("--parts", type=int, default=16)
    prepare.add_argument("--landuse", choices=settings.LANDUSE_CHOICES, default="yes")
    prepare.add_argument(
        "--round",
        choices=rounds,
        default=settings.DEFAULT_ROUND,
        help="The labelling round whose land-use decisions pick the sentences",
    )

    photos = _command(
        commands,
        "prepare-photos",
        "Build the photo pool and order",
        _prepare_photos,
        root=False,
    )
    for name in ("--compact", "--index", "--raster", "--out"):
        photos.add_argument(name, type=Path, required=True)

    worldcover_photos = _command(
        commands,
        "prepare-photos-worldcover",
        "Build the WorldCover photo pool and order",
        _prepare_photos_worldcover,
        root=False,
    )
    for name in ("--compact", "--index", "--out"):
        worldcover_photos.add_argument(name, type=Path, required=True)
    worldcover_photos.add_argument("--workers", type=int, default=16)
    worldcover_photos.add_argument("--oversample", type=int, default=130_000)

    photo_root = _command(
        commands, "photo-root", "Set up one captioner's run", _photo_root, root=False
    )
    photo_root.add_argument("--prepared", type=Path, required=True)
    photo_root.add_argument("--root", type=Path, required=True)
    photo_root.add_argument("--captioner", choices=sorted(CAPTIONERS), required=True)
    photo_root.add_argument("--legend", type=Path)
    photo_root.add_argument("--task", choices=("eunis", "worldcover"), default="eunis")
    photo_root.add_argument("--revision", default=settings.PHOTO_DATASET_REVISION)


def _add_run_commands(commands: argparse._SubParsersAction) -> None:
    work_cmd = _command(commands, "work", "Answer queued items on one GPU", _work)
    work_cmd.add_argument("--job", required=True)
    work_cmd.add_argument("--model-dir", type=Path, required=True)
    work_cmd.add_argument("--walltime-minutes", type=int, required=True)
    work_cmd.add_argument("--memory-mib", type=int, required=True)
    work_cmd.add_argument("--gpu", required=True)

    control = _command(commands, "control", "Run the controller loop", _control)
    control.add_argument("--hours", type=float, required=True)


def _add_knn_commands(commands: argparse._SubParsersAction) -> None:
    _command(commands, "knn-vectors", "Keep the pool's vectors", _knn_vectors)
    _command(
        commands,
        "sample-shapes",
        "Keep the polygons of the sample, for its map (CPU)",
        _sample_shapes,
    )
    embed = _command(
        commands,
        "knn-embed",
        "Embed the pool sentences with no stored vector (GPU)",
        _knn_embed,
    )
    embed.add_argument("--model-dir", type=Path, required=True)
    # Photo captions are embedded up to 4,096 tokens, as in the photo dataset.
    embed.add_argument("--max-tokens", type=int, default=512)
    _command(commands, "knn", "Run the KNN evaluation on one GPU", _knn)
    _command(commands, "knn-places", "Run the per-place KNN on one GPU", _knn_places)


def _add_publish_commands(commands: argparse._SubParsersAction) -> None:
    _command(commands, "fetch", "Download the published results", _fetch)
    _command(commands, "finalize", "Score and write the card", _finalize)
    _command(commands, "publish", "Upload one pool to the Hub", _publish)

    redraw = _command(
        commands,
        "redraw-maps",
        "Redraw every published map, in one commit",
        _redraw_maps,
        root=False,
    )
    redraw.add_argument("--snapshot", type=Path, required=True)
    redraw.add_argument(
        "--shapes",
        nargs="*",
        default=[],
        metavar="FOLDER=ROOT",
        help="The run root whose shapes.parquet holds a folder's polygons",
    )

    comparison = _command(
        commands,
        "publish-comparison",
        "Upload both pools and the comparison, one commit",
        _publish_comparison,
        root=False,
    )
    comparison.add_argument("--roots", type=Path, nargs="+", required=True)
    comparison.add_argument(
        "--pending", nargs="*", default=[], help="Runs still to come, one line each"
    )
    comparison.add_argument(
        "--tag", default="", help="Tag the published commit, for example v1.0"
    )
    refresh = _command(
        commands,
        "refresh-card",
        "Rebuild the root card from the published pools, one commit",
        _refresh_card,
        root=False,
    )
    refresh.add_argument(
        "--pending", nargs="*", default=[], help="Runs still to come, one line each"
    )
    backfill = _command(
        commands,
        "breakdowns",
        "Add per-source and gold tables to the published pools, one commit",
        _breakdowns,
        root=False,
    )
    backfill.add_argument("--snapshot", type=Path, required=True)


def _add_quality_commands(commands: argparse._SubParsersAction) -> None:
    quality = commands.add_parser("quality", help="Text quality audit")
    audit = quality.add_subparsers(required=True)
    score = _command(audit, "score", "Score one sample", _quality_score, root=False)
    score.add_argument("--dataset", choices=DATASETS, required=True)
    score.add_argument("--out", type=Path, required=True)
    report = _command(
        audit, "report", "Summary and boxplots", _quality_report, root=False
    )
    report.add_argument("--scores", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    card = _command(
        audit,
        "card",
        "Add the audit to the live root card, with its figures",
        _quality_card,
        root=False,
    )
    card.add_argument("--report", type=Path, required=True)


def _quality_score(args: argparse.Namespace) -> None:  # pragma: no cover
    score_dataset(args.dataset, args.out)


def _quality_report(args: argparse.Namespace) -> None:  # pragma: no cover
    report_scores(args.scores, args.out)


def _quality_card(args: argparse.Namespace) -> None:  # pragma: no cover
    publish_quality_card(args.report)


def _source_files(
    prefix: str, revision: str = settings.SOURCE_DATASET_REVISION
) -> list[str]:  # pragma: no cover
    files = HfApi().list_repo_files(
        settings.SOURCE_DATASET, repo_type="dataset", revision=revision
    )
    return [
        name for name in files if name.startswith(prefix) and name.endswith(".parquet")
    ]


# Hub reads are paced: a pause before each file, and back-off on HTTP 429.
HUB_PAUSE_S = 2.0


def _hub_file(name: str, revision: str) -> str:  # pragma: no cover
    """Download one file of the source dataset, paced and retried on HTTP 429."""
    time.sleep(HUB_PAUSE_S)
    return with_backoff(
        lambda: hf_hub_download(
            settings.SOURCE_DATASET,
            filename=name,
            repo_type="dataset",
            revision=revision,
        )
    )


def _read_source(
    names: list[str],
    columns: list[str],
    revision: str = settings.SOURCE_DATASET_REVISION,
) -> pl.DataFrame:  # pragma: no cover
    paths = [_hub_file(name, revision) for name in names]
    table = pl.read_parquet(paths, columns=columns)
    for path in paths:
        Path(path).resolve().unlink()
    return table


def _kept_rows(
    name: str, revision: str, key: str, wanted: pl.Series
) -> pl.DataFrame:  # pragma: no cover
    """Return the wanted rows of one source file; only those are read into memory."""
    path = _hub_file(name, revision)
    rows = pl.scan_parquet(path).filter(pl.col(key).is_in(wanted.implode())).collect()
    Path(path).resolve().unlink()
    return rows


def _prepare_worldcover(args: argparse.Namespace) -> None:  # pragma: no cover
    decisions = _read_source([settings.LABELLING_ROUNDS[args.round]], DECISION_COLUMNS)
    landuse = landuse_ids(decisions, args.landuse)
    files = _source_files("data/")
    pool = pl.concat(
        [
            add_cells(
                select_sentences(
                    _read_source(
                        select_part(files, part, args.parts), SENTENCE_COLUMNS
                    ),
                    landuse,
                )
            )
            for part in range(args.parts)
        ],
        how="vertical",
    )
    head = round_robin(pool, settings.SEED).head(args.oversample)
    shapes = _read_source(_source_files("polygons/shapes/"), ["polygon_id", "geometry"])
    head = head.join(shapes, on="polygon_id", how="inner").sort("position")
    raster = _write_worldcover_vrt(args.root)
    labels = label_wkb(head["geometry"].to_list(), raster, args.workers)
    order = with_worldcover_gold(head.drop("geometry"), labels, settings.LIMIT)
    order.write_parquet(args.root / "order.parquet")
    pool.select("id", "text", "cell", "polygon_id").write_parquet(
        args.root / "pool.parquet"
    )
    worldcover_legend().write_parquet(args.root / "legend.parquet")
    record = {
        "landuse": args.landuse,
        "round": args.round,
        "task": "worldcover",
        "folder": worldcover_folder(args.landuse, args.round),
    }
    write_record(args.root, record)
    sizes = f"pool {pool.height:,}, labelled {head.height:,}, order {order.height:,}"
    print(sizes)  # noqa: T201


def _prepare(args: argparse.Namespace) -> None:  # pragma: no cover
    labels = _read_source(_source_files("polygons/eunis/"), LABEL_COLUMNS)
    decisions = _read_source([settings.LABELLING_ROUNDS[args.round]], DECISION_COLUMNS)
    landuse = landuse_ids(decisions, args.landuse)
    sentence_files = _source_files("data/")
    parts = [
        build_pool(
            _read_source(
                select_part(sentence_files, part, args.parts), SENTENCE_COLUMNS
            ),
            labels,
            landuse,
        )
        for part in range(args.parts)
    ]
    pool = pl.concat(parts, how="vertical")
    order = round_robin(pool, settings.SEED).head(settings.LIMIT)
    args.root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(args.root / "order.parquet")
    pool.select(POOL_COLUMNS).write_parquet(args.root / "pool.parquet")
    write_record(args.root, {"landuse": args.landuse, "round": args.round})
    legend_csv = args.root / "eunis_legend_detailed.csv"
    urllib.request.urlretrieve(settings.LEGEND_URL, legend_csv)  # noqa: S310
    legend_table_from_csv(legend_csv).write_parquet(args.root / "legend.parquet")
    print(f"pool {pool.height:,} sentences, order {order.height:,} rows")  # noqa: T201


def _write_worldcover_vrt(folder: Path) -> Path:  # pragma: no cover
    """Write the VRT over ESA's public WorldCover tiles into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    raster = folder / "worldcover.vrt"
    raster.write_text(
        vrt([(*tile_corner(key), tile_url(key)) for key in tile_keys()]),
        encoding="utf-8",
    )
    return raster


def _prepare_photos_worldcover(args: argparse.Namespace) -> None:  # pragma: no cover
    photos = paired_photos(
        stored_index(args.index),
        captions_of(args.compact, "gemma"),
        captions_of(args.compact, "lfm"),
    )
    head = round_robin(keyed_photos(photos), settings.SEED).head(args.oversample)
    raster = _write_worldcover_vrt(args.out)
    codes = label_points(
        head["lon"].to_list(), head["lat"].to_list(), raster, args.workers
    )
    labelled = labelled_head(head, codes, len(codes))
    pool = labelled.select(
        "id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon"
    )
    order = labelled.head(settings.LIMIT).join(texts_of(photos), on="id", how="left")
    pool.write_parquet(args.out / "pool.parquet")
    order.write_parquet(args.out / "order.parquet")
    sizes = (
        f"paired {photos.height:,}, labelled {pool.height:,}, order {order.height:,}"
    )
    print(sizes)  # noqa: T201


def _prepare_photos(args: argparse.Namespace) -> None:  # pragma: no cover
    compact = args.compact
    photos = paired_photos(
        stored_index(args.index),
        captions_of(compact, "gemma"),
        captions_of(compact, "lfm"),
    )
    photos = gold_codes_of(photos, args.raster)
    pool = eligible_pool(photos)
    order = sampled_order(pool, texts_of(photos), settings.SEED, settings.LIMIT)
    args.out.mkdir(parents=True, exist_ok=True)
    pool.write_parquet(args.out / "pool.parquet")
    order.write_parquet(args.out / "order.parquet")
    print(f"eligible {pool.height:,} photos, order {order.height:,}")  # noqa: T201


def _photo_root(args: argparse.Namespace) -> None:  # pragma: no cover
    args.root.mkdir(parents=True, exist_ok=True)
    order = pl.read_parquet(args.prepared / "order.parquet")
    for_captioner(order, args.captioner).write_parquet(args.root / "order.parquet")
    pl.read_parquet(args.prepared / "pool.parquet").write_parquet(
        args.root / "pool.parquet"
    )
    folder = f"photos-{args.captioner}"
    if args.task == "worldcover":
        worldcover_legend().write_parquet(args.root / "legend.parquet")
        folder = f"worldcover-{folder}"
    else:
        shutil.copyfile(args.legend, args.root / "legend.parquet")
    record = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": args.captioner,
        "task": args.task,
        "folder": folder,
        "source_revision": args.revision,
    }
    write_record(args.root, record)


def _work(args: argparse.Namespace) -> None:  # pragma: no cover
    from georeset_corpus_assessment.engine import VllmEngine  # noqa: PLC0415

    started = time.monotonic()
    record = RunRecord.read(args.root)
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
            dataset_revision=record.dataset_revision,
            seed=settings.SEED,
            engine=settings.ENGINE,
            gpu=args.gpu,
            task=record.task,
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
    grid = Grid(run=_run, root=home_relative(args.root, Path.home()))
    memory_file = args.root / "controller.json"
    stop_at = time.monotonic() + args.hours * 3600
    while time.monotonic() < stop_at:
        memory = load_memory(memory_file.read_text() if memory_file.exists() else "")
        report = cycle(grid, setup, memory, datetime.now().astimezone())
        _write_atomic(memory_file, dump_memory(memory))
        _write_atomic(args.root / "status.json", json.dumps(report, indent=1))
        if report["finished"]:
            _finalize(args)
            _publish(args)
            (args.root / "PUBLISHED").touch()
            return
        time.sleep(CYCLE_SECONDS)


def _write_atomic(path: Path, text: str) -> None:  # pragma: no cover
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _knn_vectors(args: argparse.Namespace) -> None:  # pragma: no cover
    pool = pl.read_parquet(args.root / "pool.parquet", columns=["id", "text"])
    decisions = settings.LABELLING_ROUNDS[RunRecord.read(args.root).labelling_round]
    keys = _read_source([decisions], ["id", "text_sha256"]).filter(
        pl.col("id").is_in(pool["id"].implode())
    )
    wanted = keys["text_sha256"].unique()
    revision = settings.EMBEDDINGS_REVISION
    kept = [
        _kept_rows(name, revision, "text_sha256", wanted).select(
            "text_sha256", "vector"
        )
        for name in _source_files("embeddings/", revision)
    ]
    vectors = vectors_by_key(keys, pl.concat(kept))
    fill_by_text(pool, vectors).write_parquet(args.root / "vectors.parquet")


def _shapes(root: Path) -> list:  # pragma: no cover
    """Return the polygons of the sample, when ``sample-shapes`` has kept them."""
    path = root / SHAPES_FILE
    if not path.exists():
        return []
    import shapely  # noqa: PLC0415

    return list(shapely.from_wkb(pl.read_parquet(path)["geometry"].to_list()))


def _sample_shapes(args: argparse.Namespace) -> None:  # pragma: no cover
    wanted = pl.read_parquet(args.root / "order.parquet")["polygon_id"].unique()
    kept = [
        _kept_rows(name, settings.SOURCE_DATASET_REVISION, "polygon_id", wanted)
        for name in _source_files("polygons/shapes/")
    ]
    shapes = pl.concat(kept).select("polygon_id", "geometry")
    shapes.write_parquet(args.root / SHAPES_FILE)
    print(f"shapes {shapes.height:,} of {wanted.len():,} polygons")  # noqa: T201


def _knn_embed(args: argparse.Namespace) -> None:  # pragma: no cover
    from georeset_corpus_assessment.embedding import (  # noqa: PLC0415
        VllmEncoder,
        embed_missing,
    )

    pool = pl.read_parquet(args.root / "pool.parquet", columns=["id", "text"])
    stored = args.root / "vectors.parquet"
    vectors = (
        pl.read_parquet(stored)
        if stored.exists()
        else pl.DataFrame(schema={"id": pl.String})
    )
    filled, record = embed_missing(
        pool, vectors, VllmEncoder(args.model_dir, args.max_tokens)
    )
    temporary = stored.with_suffix(".tmp.parquet")
    filled.write_parquet(temporary)
    temporary.replace(stored)
    _write_atomic(args.root / "embedded.json", json.dumps(record, indent=1))
    print(record)  # noqa: T201


def _sets(root: Path, legend: Legend) -> Sets:  # pragma: no cover
    pool = pl.read_parquet(root / "pool.parquet")
    parents = with_parent(pool)["parent"].to_list()
    return build_sets(
        pool,
        pl.read_parquet(root / "order.parquet"),
        pl.read_parquet(root / "vectors.parquet"),
        legend=legend,
        area=choose_test_area(parents, settings.SEED, TEST_SHARE),
    )


def _write(
    folder: Path, tables: dict[str, pl.DataFrame], summary: dict
) -> None:  # pragma: no cover
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, tables["metrics"], sep="\n")  # noqa: T201


def _knn(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    sets = _sets(args.root, legend)
    report = run_knn(sets, legend=legend, nearest=GpuNearest())
    tables = {
        "predictions": report.predictions,
        "neighbours": report.neighbours,
        "metrics": report.metrics,
        "regions": sets.regions,
    }
    _write(args.root / KNN_DIR, tables, sets.summary)


def _knn_places(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    report = run_places(_sets(args.root, legend), legend=legend, nearest=GpuNearest())
    tables = {"predictions": report.predictions, "metrics": report.metrics}
    _write(args.root / PLACES_DIR, tables, report.summary)


def _fetch(args: argparse.Namespace) -> None:  # pragma: no cover
    # The published answers become the one result item that finalize reads.
    path = f"{RunRecord.read(args.root).prefix}{PREDICTIONS}"
    snapshot_download(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        allow_patterns=[path],
        local_dir=args.root / "published",
    )
    (args.root / "results").mkdir(exist_ok=True)
    (args.root / "published" / path).rename(
        args.root / "results" / "item-00000.parquet"
    )


def _finalize(args: argparse.Namespace) -> None:  # pragma: no cover
    legend = load_legend(pl.read_parquet(args.root / "legend.parquet"))
    pool = pl.scan_parquet(args.root / "pool.parquet").select(pl.len()).collect().item()
    knn, places = _knn_and_places(args.root)
    record = RunRecord.read(args.root)
    inputs = CardInputs(
        legend,
        load_land(),
        pool,
        landuse=record.landuse,
        knn=knn,
        places=places,
        labelling_round=record.labelling_round,
        unit=record.unit,
        captioner=record.captioner,
        source_revision=record.source_revision,
        task=record.task,
        shapes=_shapes(args.root),
    )
    final = args.root / "final"
    metrics = finalize(args.root / "results", final, inputs)
    model, knn_answers = read_answers(
        final / PREDICTIONS, args.root / KNN_DIR / PREDICTIONS
    )
    sources = _sources(args.root, record, model["id"])
    write_breakdown(final, breakdown(model, knn_answers, sources, legend))
    print(metrics)  # noqa: T201


def _sources(
    root: Path, record: RunRecord, ids: pl.Series
) -> pl.DataFrame:  # pragma: no cover
    """Return each text's source: a photo's platform, or a sentence's corpus source.

    Sentence sources are read from the corpus once and kept in the run root.
    """
    if record.unit == "photo":
        return photo_sources(ids)
    path = root / SOURCES_FILE
    if not path.exists():
        _corpus_sources(ids, record.dataset_revision).write_parquet(path)
    return pl.read_parquet(path)


def _corpus_sources(ids: pl.Series, revision: str) -> pl.DataFrame:  # pragma: no cover
    """Look up the corpus source of each sentence id, one corpus file at a time."""
    return pl.concat(
        _kept_rows(name, revision, "id", ids).select("id", "source")
        for name in _source_files("data/", revision)
    )


def _knn_and_places(
    root: Path,
) -> tuple[KnnResults | None, PlaceResults | None]:  # pragma: no cover
    knn, places = root / KNN_DIR, root / PLACES_DIR
    return (
        _read(
            knn, lambda m, s: KnnResults(m, s, pl.read_parquet(knn / "regions.parquet"))
        ),
        _read(places, PlaceResults),
    )


def _variant(root: Path) -> Variant:  # pragma: no cover
    record = json.loads((root / "final" / "summary.json").read_text(encoding="utf-8"))
    run = RunRecord.read(root)
    knn, places = _knn_and_places(root)
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(root / "final" / "metrics.parquet"),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=knn,
        places=places,
        polygon_map=(root / "final" / POLYGON_MAP).exists(),
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        # A pool in a land-use folder has no folder of its own on the root card.
        folder=run.prefix if run.folder else "",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        breakdown=read_breakdown(root / "final"),
    )


def _read[T](
    folder: Path, make: Callable[[pl.DataFrame, dict], T]
) -> T | None:  # pragma: no cover
    if not (folder / "metrics.parquet").exists():
        return None
    summary = json.loads((folder / "summary.json").read_text())
    return make(pl.read_parquet(folder / "metrics.parquet"), summary)


def _publish(args: argparse.Namespace) -> None:  # pragma: no cover
    record = RunRecord.read(args.root)
    _commit(
        operations(
            args.root / "final", _experiment_folders(args.root), prefix=record.prefix
        ),
        f"Publish the land use = {record.landuse} pool labelled by "
        f"{record.labelling_round}",
    )


def _redraw_maps(args: argparse.Namespace) -> None:  # pragma: no cover
    # One download of the files the maps need, then one commit of every map.
    snapshot_download(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        allow_patterns=[f"*/{PREDICTIONS}", "*/summary.json", "*/knn/regions.parquet"],
        local_dir=args.snapshot,
    )
    roots = dict(pair.split("=", 1) for pair in args.shapes)
    shapes = {folder: _shapes(Path(root)) for folder, root in roots.items()}
    uploads = redraw_operations(args.snapshot, load_land(), shapes)
    print(f"maps {len(uploads)}")  # noqa: T201
    _commit(uploads, "Redraw every map in one design, unwrapping the antimeridian")


def _refresh_card(args: argparse.Namespace) -> None:  # pragma: no cover
    print(publish_root_card(args.pending))  # noqa: T201


def _breakdowns(args: argparse.Namespace) -> None:  # pragma: no cover
    # One download of the answers, one pass over the corpus, then one commit.
    api = HfApi(token=_token())
    head = api.repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha
    snapshot_download(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        revision=head,
        allow_patterns=[f"*/{PREDICTIONS}", "*/summary.json", f"*/{BY_SOURCE}"],
        local_dir=args.snapshot,
    )
    records = {
        folder: _published_record(folder)
        for folder in folders_without_breakdown(args.snapshot)
    }
    corpus = _sentence_sources(records)
    legends = {
        "eunis": _eunis_legend(args.snapshot),
        "worldcover": load_legend(worldcover_legend()),
    }
    uploads = [
        CommitOperationAdd(path.relative_to(args.snapshot).as_posix(), str(path))
        for folder, record in records.items()
        for path in _write_folder_breakdown(
            folder, record, corpus, legends[record.task]
        )
    ]
    _commit(uploads, "Add per-source scores and gold class counts", parent=head)


def _sentence_sources(
    records: dict[Path, RunRecord],
) -> pl.DataFrame:  # pragma: no cover
    """Look up, in one pass over the corpus, the source of every pool sentence."""
    ids = [
        pl.read_parquet(folder / PREDICTIONS, columns=["id"])["id"]
        for folder, record in records.items()
        if record.unit != "photo"
    ]
    if not ids:
        return pl.DataFrame(schema={"id": pl.String, "source": pl.String})
    return _corpus_sources(pl.concat(ids).unique(), settings.SOURCE_DATASET_REVISION)


def _write_folder_breakdown(
    folder: Path, record: RunRecord, corpus: pl.DataFrame, legend: Legend
) -> list[Path]:  # pragma: no cover
    """Slice one published pool folder and write its tables into it."""
    model, knn_answers = read_answers(
        folder / PREDICTIONS, folder / KNN_DIR / PREDICTIONS
    )
    sources = photo_sources(model["id"]) if record.unit == "photo" else corpus
    print(f"{folder.name}: {model.height:,} texts")  # noqa: T201
    return write_breakdown(folder, breakdown(model, knn_answers, sources, legend))


def _published_record(folder: Path) -> RunRecord:  # pragma: no cover
    written = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return RunRecord(
        landuse=written["landuse"],
        task=written.get("task", "eunis"),
        unit=written.get("unit", "sentence"),
    )


def _eunis_legend(folder: Path) -> Legend:  # pragma: no cover
    legend_csv = folder / "eunis_legend_detailed.csv"
    urllib.request.urlretrieve(settings.LEGEND_URL, legend_csv)  # noqa: S310
    return load_legend(legend_table_from_csv(legend_csv))


def _publish_comparison(args: argparse.Namespace) -> None:  # pragma: no cover
    # The root card lists the pools in the order given; the first one leads.
    variants = [_variant(root) for root in args.roots]
    uploads = [
        op
        for root, variant in zip(args.roots, variants, strict=True)
        for op in operations(
            root / "final", _experiment_folders(root), prefix=variant.prefix
        )
    ]
    readme = render_comparison(variants, args.pending)
    existing = HfApi().list_repo_files(settings.RESULTS_DATASET, repo_type="dataset")
    commit = _commit(
        [*uploads, *comparison_operations(readme), *legacy_deletions(existing)],
        "Publish every pool and the root card",
    )
    _tag(commit, args.tag)


def _tag(commit: str, tag: str) -> None:  # pragma: no cover
    """Tag the published commit, when a tag is given."""
    if tag:
        HfApi(token=_token()).create_tag(
            settings.RESULTS_DATASET, tag=tag, revision=commit, repo_type="dataset"
        )


def _experiment_folders(root: Path) -> list[Path]:  # pragma: no cover
    return [folder for folder in (root / KNN_DIR, root / PLACES_DIR) if folder.is_dir()]


def _token() -> str:  # pragma: no cover
    return os.environ.get("HF_TOKEN") or (Path.home() / ".hf_token").read_text().strip()


def _commit(
    commit_operations: list, message: str, parent: str | None = None
) -> str:  # pragma: no cover
    """Make one Hub commit and return its id, refused if ``parent`` is not the head."""
    info = HfApi(token=_token()).create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=commit_operations,
        commit_message=message,
        parent_commit=parent,
    )
    return info.oid


if __name__ == "__main__":
    raise SystemExit(main())
