from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import (
    ALL_POLLUTANTS,
    DEFAULT_END_DATE,
    DEFAULT_LOCATION_ID,
    DEFAULT_LOCATION_LABEL,
    DEFAULT_START_DATE,
    RAW_DIR,
    ensure_directories,
    get_api_key,
)
from .openaq_client import OpenAQClient, download_archive_range, flatten_hourly_api_response


def collect_from_archive(
    location_id: int = DEFAULT_LOCATION_ID,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    output_path: Path | None = None,
) -> Path:
    ensure_directories()
    output_path = output_path or RAW_DIR / (
        f"openaq_torino_rubino_{start_date}_{end_date}_raw.csv"
    )

    result = download_archive_range(
        location_id=location_id,
        start_date=start_date,
        end_date=end_date,
        output_path=output_path,
    )
    print(
        f"Saved {len(result.dataframe):,} raw rows from "
        f"{result.downloaded_files} archive files to {output_path}"
    )
    if result.missing_files:
        print(f"Archive files missing or empty: {result.missing_files}")
    return output_path


def collect_from_api(
    location_id: int = DEFAULT_LOCATION_ID,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    pollutants: list[str] | None = None,
    output_path: Path | None = None,
) -> Path:
    ensure_directories()
    if not get_api_key():
        raise RuntimeError(
            "OPENAQ_API_KEY is required for API collection. "
            "Use .env or run with --source archive."
        )

    pollutants = pollutants or ALL_POLLUTANTS
    output_path = output_path or RAW_DIR / (
        f"openaq_api_torino_rubino_{start_date}_{end_date}_raw.csv"
    )

    client = OpenAQClient()
    try:
        sensors = client.list_location_sensors(location_id)
        frames: list[pd.DataFrame] = []
        for sensor in sensors:
            parameter = (sensor.get("parameter") or {}).get("name")
            if parameter not in pollutants:
                continue
            sensor_id = sensor["id"]
            rows = client.sensor_hours(
                sensor_id=sensor_id,
                datetime_from=start_date,
                datetime_to=end_date,
            )
            frame = flatten_hourly_api_response(
                rows,
                location_id=location_id,
                station_name=DEFAULT_LOCATION_LABEL,
            )
            frame["sensors_id"] = sensor_id
            frames.append(frame)

        if not frames:
            raise RuntimeError("No API measurements were returned for the selected sensors.")

        data = pd.concat(frames, ignore_index=True).sort_values(["datetime", "parameter"])
        data.to_csv(output_path, index=False)
        print(f"Saved {len(data):,} raw API rows to {output_path}")
        return output_path
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect OpenAQ air-quality data.")
    parser.add_argument("--source", choices=["archive", "api"], default="archive")
    parser.add_argument("--location-id", type=int, default=DEFAULT_LOCATION_ID)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.source == "api":
        collect_from_api(args.location_id, args.start_date, args.end_date, output_path=args.output)
    else:
        collect_from_archive(
            args.location_id,
            args.start_date,
            args.end_date,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
