"""Command line entry point: collect, build, train."""

from __future__ import annotations

import argparse
import logging

from transit_delay import config


def _cmd_collect(args: argparse.Namespace) -> int:
    from transit_delay import collector
    from transit_delay.client import TransitClient

    stations = config.load_stations(args.stations)
    with TransitClient(config.base_url(), config.user_agent()) as client:
        total = collector.run(
            client,
            stations,
            args.raw_dir,
            interval_seconds=args.interval,
            max_polls=args.max_polls,
            duration_minutes=args.duration,
        )
    print(f"wrote {total} rows to {args.raw_dir}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    from transit_delay import features, weather
    from transit_delay.storage import read_observations

    raw = read_observations(args.input)
    provider = weather.OpenMeteoWeather() if args.weather else None
    dataset = features.build_dataset(raw, weather=provider)
    features.write_dataset(dataset, args.output)
    print(f"{len(raw)} observations -> {len(dataset)} labelled departures -> {args.output}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import pandas as pd

    from transit_delay import model

    dataset = pd.read_parquet(args.dataset)
    result = model.train_and_evaluate(dataset, test_fraction=args.test_fraction)
    model.save_outputs(result, model_path=args.model, report_dir=args.report_dir)
    print(model.format_summary(result))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transit-delay", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="poll departures and append them to data/raw")
    collect.add_argument("--stations", default="config/stations.yaml")
    collect.add_argument("--raw-dir", default="data/raw")
    collect.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    collect.add_argument("--duration", type=int, default=20, help="minutes of departures to request per poll")
    collect.add_argument("--max-polls", type=int, default=None, help="stop after this many polls (default: run until interrupted)")
    collect.set_defaults(func=_cmd_collect)

    build = sub.add_parser("build", help="turn raw observations into a labelled feature table")
    build.add_argument("--input", default="data/raw", help="raw CSV file or directory")
    build.add_argument("--output", default="data/processed/dataset.parquet")
    build.add_argument("--weather", action="store_true", help="join hourly weather from Open-Meteo (needs network)")
    build.set_defaults(func=_cmd_build)

    train = sub.add_parser("train", help="fit the model, compare with baselines, write reports")
    train.add_argument("--dataset", default="data/processed/dataset.parquet")
    train.add_argument("--model", default="models/model.joblib")
    train.add_argument("--report-dir", default="reports")
    train.add_argument("--test-fraction", type=float, default=0.2)
    train.set_defaults(func=_cmd_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # httpx logs every request at INFO, which drowns the per-poll summary.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    return args.func(args)
