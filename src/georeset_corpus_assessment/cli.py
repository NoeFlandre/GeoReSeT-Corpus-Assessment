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
- ``finalize``: score the results and write the dataset card.
- ``publish``: push the answers, metrics and card to the Hub in one commit.
- ``publish-comparison``: push every pool and the root card, then tag the release.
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
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import KnnResults, PlaceResults
from georeset_corpus_assessment.comparison import Variant, render_comparison
from georeset_corpus_assessment.control import Setup, cycle
from georeset_corpus_assessment.controller import dump_memory, load_memory
from georeset_corpus_assessment.engine import max_num_seqs
from georeset_corpus_assessment.g5k import CommandError, Grid, home_relative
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
    POLYGON_MAP,
    PREDICTIONS,
    CardInputs,
    comparison_operations,
    finalize,
    folder_prefix,
    legacy_deletions,
    operations,
    redraw_operations,
)
from georeset_corpus_assessment.quality_hub import (
    DATASETS,
    publish_quality_card,
    report_scores,
    score_dataset,
)
from georeset_corpus_assessment.sampling import round_robin
from georeset_corpus_assessment.scoring import Summary
from georeset_corpus_assessment.search import GpuNearest
from georeset_corpus_assessment.worker import Limits, WorkerJob, claim_count, work
from georeset_corpus_assessment.worldcover import (
    ROUND_SHORT,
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
KNN_DIR = "knn"
SHAPES_FILE = "shapes.parquet"
PLACES_DIR = "knn_places"
POOL_COLUMNS = ["id", "text", "cell", "polygon_id", "gold_codes"]
STOP_BEFORE_END_MINUTES = 20
IDLE_MINUTES = 10


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    """Parse the command line and dispatch to one command."""
    args = _build_parser().parse_args(argv)
    args.handler(args)
    return 0


def _add_photo_commands(  # pragma: no cover
    commands: argparse._SubParsersAction,
) -> None:
    photos_cmd = commands.add_parser(
        "prepare-photos", help="Build the photo pool and order"
    )
    photos_cmd.add_argument("--compact", type=Path, required=True)
    photos_cmd.add_argument("--index", type=Path, required=True)
    photos_cmd.add_argument("--raster", type=Path, required=True)
    photos_cmd.add_argument("--out", type=Path, required=True)
    photos_cmd.set_defaults(handler=_prepare_photos)

    wc_photos_cmd = commands.add_parser(
        "prepare-photos-worldcover", help="Build the WorldCover photo pool and order"
    )
    wc_photos_cmd.add_argument("--compact", type=Path, required=True)
    wc_photos_cmd.add_argument("--index", type=Path, required=True)
    wc_photos_cmd.add_argument("--out", type=Path, required=True)
    wc_photos_cmd.add_argument("--workers", type=int, default=16)
    wc_photos_cmd.add_argument("--oversample", type=int, default=130_000)
    wc_photos_cmd.set_defaults(handler=_prepare_photos_worldcover)

    photo_root_cmd = commands.add_parser(
        "photo-root", help="Set up one captioner's run"
    )
    photo_root_cmd.add_argument("--prepared", type=Path, required=True)
    photo_root_cmd.add_argument("--root", type=Path, required=True)
    photo_root_cmd.add_argument(
        "--captioner", choices=sorted(CAPTIONERS), required=True
    )
    photo_root_cmd.add_argument("--legend", type=Path)
    photo_root_cmd.add_argument(
        "--task", choices=("eunis", "worldcover"), default="eunis"
    )
    photo_root_cmd.add_argument("--revision", default=settings.PHOTO_DATASET_REVISION)
    photo_root_cmd.set_defaults(handler=_photo_root)


def _add_knn_commands(  # pragma: no cover
    commands: argparse._SubParsersAction,
) -> None:
    vectors_cmd = commands.add_parser("knn-vectors", help="Keep the pool's vectors")
    vectors_cmd.add_argument("--root", type=Path, required=True)
    vectors_cmd.set_defaults(handler=_knn_vectors)

    shapes_cmd = commands.add_parser(
        "sample-shapes", help="Keep the polygons of the sample, for its map (CPU)"
    )
    shapes_cmd.add_argument("--root", type=Path, required=True)
    shapes_cmd.set_defaults(handler=_sample_shapes)

    embed_cmd = commands.add_parser(
        "knn-embed", help="Embed the pool sentences with no stored vector (GPU)"
    )
    embed_cmd.add_argument("--root", type=Path, required=True)
    embed_cmd.add_argument("--model-dir", type=Path, required=True)
    # Photo captions are embedded up to 4,096 tokens, as in the photo dataset.
    embed_cmd.add_argument("--max-tokens", type=int, default=512)
    embed_cmd.set_defaults(handler=_knn_embed)

    knn_cmd = commands.add_parser("knn", help="Run the KNN evaluation on one GPU")
    knn_cmd.add_argument("--root", type=Path, required=True)
    knn_cmd.set_defaults(handler=_knn)

    places_cmd = commands.add_parser(
        "knn-places", help="Run the per-place KNN on one GPU"
    )
    places_cmd.add_argument("--root", type=Path, required=True)
    places_cmd.set_defaults(handler=_knn_places)


def _build_parser() -> argparse.ArgumentParser:  # pragma: no cover
    parser = argparse.ArgumentParser(prog="georeset-assess")
    commands = parser.add_subparsers(required=True)

    worldcover_cmd = commands.add_parser("prepare-worldcover", help="WorldCover pool")
    worldcover_cmd.add_argument("--root", type=Path, required=True)
    worldcover_cmd.add_argument("--parts", type=int, default=16)
    worldcover_cmd.add_argument("--workers", type=int, default=16)
    worldcover_cmd.add_argument("--oversample", type=int, default=140_000)
    worldcover_cmd.add_argument(
        "--round", choices=tuple(settings.LABELLING_ROUNDS), required=True
    )
    worldcover_cmd.add_argument("--landuse", choices=("yes", "no"), default="yes")
    worldcover_cmd.set_defaults(handler=_prepare_worldcover)

    prepare_cmd = commands.add_parser("prepare", help="Build the order and legend")
    prepare_cmd.add_argument("--root", type=Path, required=True)
    prepare_cmd.add_argument("--parts", type=int, default=16)
    prepare_cmd.add_argument(
        "--landuse", choices=settings.LANDUSE_CHOICES, default="yes"
    )
    prepare_cmd.add_argument(
        "--round",
        choices=tuple(settings.LABELLING_ROUNDS),
        default=settings.DEFAULT_ROUND,
        help="The labelling round whose land-use decisions pick the sentences",
    )
    prepare_cmd.set_defaults(handler=_prepare)

    _add_photo_commands(commands)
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

    _add_knn_commands(commands)

    fetch_cmd = commands.add_parser("fetch", help="Download the published results")
    fetch_cmd.add_argument("--root", type=Path, required=True)
    fetch_cmd.set_defaults(handler=_fetch)

    finalize_cmd = commands.add_parser("finalize", help="Score and write the card")
    finalize_cmd.add_argument("--root", type=Path, required=True)
    finalize_cmd.set_defaults(handler=_finalize)

    publish_cmd = commands.add_parser("publish", help="Upload one pool to the Hub")
    publish_cmd.add_argument("--root", type=Path, required=True)
    publish_cmd.set_defaults(handler=_publish)

    redraw_cmd = commands.add_parser(
        "redraw-maps", help="Redraw every published map, in one commit"
    )
    redraw_cmd.add_argument("--snapshot", type=Path, required=True)
    redraw_cmd.add_argument(
        "--shapes",
        nargs="*",
        default=[],
        metavar="FOLDER=ROOT",
        help="The run root whose shapes.parquet holds a folder's polygons",
    )
    redraw_cmd.set_defaults(handler=_redraw_maps)

    comparison_cmd = commands.add_parser(
        "publish-comparison", help="Upload both pools and the comparison, one commit"
    )
    comparison_cmd.add_argument("--roots", type=Path, nargs="+", required=True)
    comparison_cmd.add_argument(
        "--pending", nargs="*", default=[], help="Runs still to come, one line each"
    )
    comparison_cmd.add_argument(
        "--tag", default="", help="Tag the published commit, for example v1.0"
    )
    comparison_cmd.set_defaults(handler=_publish_comparison)

    _add_quality_commands(commands)
    return parser


def _add_quality_commands(  # pragma: no cover
    commands: argparse._SubParsersAction,
) -> None:
    quality_cmd = commands.add_parser("quality", help="Text quality audit")
    quality_commands = quality_cmd.add_subparsers(required=True)
    score_cmd = quality_commands.add_parser("score", help="Score one sample")
    score_cmd.add_argument("--dataset", choices=DATASETS, required=True)
    score_cmd.add_argument("--out", type=Path, required=True)
    score_cmd.set_defaults(handler=_quality_score)
    report_cmd = quality_commands.add_parser("report", help="Summary and boxplots")
    report_cmd.add_argument("--scores", type=Path, required=True)
    report_cmd.add_argument("--out", type=Path, required=True)
    report_cmd.set_defaults(handler=_quality_report)
    card_cmd = quality_commands.add_parser(
        "card", help="Add the audit to the live root card, with its figures"
    )
    card_cmd.add_argument("--report", type=Path, required=True)
    card_cmd.set_defaults(handler=_quality_card)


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
HUB_RETRIES = 6
RATE_LIMITED = 429


def _hub_file(name: str, revision: str) -> str:  # pragma: no cover
    """Download one file of the source dataset, paced and retried on HTTP 429."""
    from huggingface_hub.errors import HfHubHTTPError  # noqa: PLC0415

    delay = HUB_PAUSE_S
    for attempt in range(HUB_RETRIES):
        time.sleep(HUB_PAUSE_S)
        try:
            return hf_hub_download(
                settings.SOURCE_DATASET,
                filename=name,
                repo_type="dataset",
                revision=revision,
            )
        except HfHubHTTPError as error:
            status = getattr(error.response, "status_code", None)
            if status != RATE_LIMITED or attempt == HUB_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2
    msg = f"{name}: still rate limited"
    raise RuntimeError(msg)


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


def worldcover_folder(landuse: str, labelling_round: str) -> str:
    """Return the Hub folder of a WorldCover run: yes runs keep their old names."""
    short = ROUND_SHORT[labelling_round]
    return (
        f"worldcover-{short}" if landuse == "yes" else f"worldcover-{landuse}-{short}"
    )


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
    (args.root / "variant.json").write_text(json.dumps(record), encoding="utf-8")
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
    (args.root / "variant.json").write_text(
        json.dumps({"landuse": args.landuse, "round": args.round}), encoding="utf-8"
    )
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
    (args.root / "variant.json").write_text(json.dumps(record), encoding="utf-8")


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
            dataset_revision=_source_revision(args.root),
            seed=settings.SEED,
            engine=settings.ENGINE,
            gpu=args.gpu,
            task=_record(args.root).get("task", "eunis"),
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
    decisions = settings.LABELLING_ROUNDS[_round(args.root)]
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
    path = f"{folder_prefix(_record(args.root))}{PREDICTIONS}"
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
    inputs = CardInputs(
        legend,
        load_land(),
        pool,
        landuse=_landuse(args.root),
        knn=knn,
        places=places,
        labelling_round=_round(args.root),
        unit=_record(args.root).get("unit", "sentence"),
        captioner=_record(args.root).get("captioner", ""),
        source_revision=_record(args.root).get("source_revision", ""),
        task=_record(args.root).get("task", "eunis"),
        shapes=_shapes(args.root),
    )
    metrics = finalize(args.root / "results", args.root / "final", inputs)
    print(metrics)  # noqa: T201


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


def _variant_record(root: Path) -> dict:  # pragma: no cover
    return json.loads((root / "variant.json").read_text(encoding="utf-8"))


def _record(root: Path) -> dict:  # pragma: no cover
    return _variant_record(root)


def _source_revision(root: Path) -> str:  # pragma: no cover
    # A photo run records its own source; a corpus run the pinned corpus revision.
    return (
        _variant_record(root).get("source_revision") or settings.SOURCE_DATASET_REVISION
    )


def _landuse(root: Path) -> str:  # pragma: no cover
    return _variant_record(root)["landuse"]


def _round(root: Path) -> str:  # pragma: no cover
    # Roots made before the rounds were recorded are from the default round.
    return _variant_record(root).get("round", settings.DEFAULT_ROUND)


def _variant(root: Path) -> Variant:  # pragma: no cover
    record = json.loads((root / "final" / "summary.json").read_text(encoding="utf-8"))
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
        folder=folder_prefix(_record(root)) if "folder" in _record(root) else "",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
    )


def _read[T](
    folder: Path, make: Callable[[pl.DataFrame, dict], T]
) -> T | None:  # pragma: no cover
    if not (folder / "metrics.parquet").exists():
        return None
    summary = json.loads((folder / "summary.json").read_text())
    return make(pl.read_parquet(folder / "metrics.parquet"), summary)


def _publish(args: argparse.Namespace) -> None:  # pragma: no cover
    landuse, labelling_round = _landuse(args.root), _round(args.root)
    _commit(
        operations(
            args.root / "final",
            _experiment_folders(args.root),
            prefix=folder_prefix(_record(args.root)),
        ),
        f"Publish the land use = {landuse} pool labelled by {labelling_round}",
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


def _commit(commit_operations: list, message: str) -> str:  # pragma: no cover
    """Make one Hub commit and return its id."""
    info = HfApi(token=_token()).create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=commit_operations,
        commit_message=message,
    )
    return info.oid


if __name__ == "__main__":
    raise SystemExit(main())
