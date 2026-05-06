from __future__ import annotations

import argparse
from pathlib import Path

from .cleaning import process_raw_file
from .config import (
    DEFAULT_END_DATE,
    DEFAULT_LOCATION_ID,
    DEFAULT_START_DATE,
    DEFAULT_TARGET_POLLUTANT,
    RAW_DIR,
    ensure_directories,
)
from .data_collection import collect_from_api, collect_from_archive
from .eda import create_eda_figures
from .features import build_feature_file
from .modeling import train_and_evaluate


def run_pipeline(
    source: str = "archive",
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    location_id: int = DEFAULT_LOCATION_ID,
    target_pollutant: str = DEFAULT_TARGET_POLLUTANT,
    force_download: bool = False,
) -> None:
    ensure_directories()
    raw_path = RAW_DIR / f"openaq_torino_rubino_{start_date}_{end_date}_raw.csv"

    if raw_path.exists() and not force_download:
        print(f"Using existing raw file: {raw_path}")
    elif source == "api":
        raw_path = collect_from_api(
            location_id=location_id,
            start_date=start_date,
            end_date=end_date,
            output_path=raw_path,
        )
    else:
        raw_path = collect_from_archive(
            location_id=location_id,
            start_date=start_date,
            end_date=end_date,
            output_path=raw_path,
        )

    cleaned_path, hourly_path = process_raw_file(raw_path, target_pollutant=target_pollutant)
    feature_path = build_feature_file(hourly_path, target_pollutant=target_pollutant)
    create_eda_figures(cleaned_path, hourly_path, target_pollutant=target_pollutant)
    train_and_evaluate(feature_path, target_pollutant=target_pollutant)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full air-quality forecasting pipeline.")
    parser.add_argument("--source", choices=["archive", "api"], default="archive")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--location-id", type=int, default=DEFAULT_LOCATION_ID)
    parser.add_argument("--target", default=DEFAULT_TARGET_POLLUTANT)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    run_pipeline(
        source=args.source,
        start_date=args.start_date,
        end_date=args.end_date,
        location_id=args.location_id,
        target_pollutant=args.target,
        force_download=args.force_download,
    )


if __name__ == "__main__":
    main()
