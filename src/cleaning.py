from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import (
    ALL_POLLUTANTS,
    DEFAULT_TARGET_POLLUTANT,
    DEFAULT_TIMEZONE,
    PROCESSED_DIR,
    ensure_directories,
)


MAX_REASONABLE_VALUES = {
    "pm25": 500.0,
    "pm10": 1000.0,
    "no2": 750.0,
    "o3": 750.0,
}


def clean_raw_measurements(raw_path: Path, pollutants: list[str] | None = None) -> pd.DataFrame:
    pollutants = pollutants or ALL_POLLUTANTS
    data = pd.read_csv(raw_path)
    data.columns = [column.strip().lower() for column in data.columns]

    data["parameter"] = data["parameter"].str.lower().str.strip()
    data = data[data["parameter"].isin(pollutants)].copy()
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["datetime", "parameter", "value"])

    data["datetime_utc"] = pd.to_datetime(data["datetime"], utc=True, errors="coerce")
    data = data.dropna(subset=["datetime_utc"]).copy()
    data["datetime_local"] = data["datetime_utc"].dt.tz_convert(DEFAULT_TIMEZONE)

    data = data[data["value"] >= 0].copy()
    for pollutant, max_value in MAX_REASONABLE_VALUES.items():
        mask = (data["parameter"] == pollutant) & (data["value"] > max_value)
        data = data.loc[~mask].copy()

    sort_columns = ["datetime_utc", "parameter", "sensors_id"]
    existing_sort_columns = [column for column in sort_columns if column in data.columns]
    data = data.sort_values(existing_sort_columns)

    group_columns = [
        "datetime_utc",
        "datetime_local",
        "location_id",
        "station_name",
        "location",
        "lat",
        "lon",
        "parameter",
        "units",
    ]
    group_columns = [column for column in group_columns if column in data.columns]

    cleaned = (
        data.groupby(group_columns, dropna=False, as_index=False)["value"]
        .mean()
        .sort_values(["datetime_utc", "parameter"])
    )
    return cleaned


def build_target_hourly_series(
    cleaned: pd.DataFrame,
    target_pollutant: str = DEFAULT_TARGET_POLLUTANT,
) -> pd.DataFrame:
    target = cleaned[cleaned["parameter"] == target_pollutant].copy()
    if target.empty:
        raise ValueError(f"No rows found for target pollutant: {target_pollutant}")

    target = target.sort_values("datetime_local").set_index("datetime_local")
    hourly = target["value"].resample("h").mean().to_frame(name="value")
    hourly["was_missing"] = hourly["value"].isna()
    hourly["value_model"] = hourly["value"].interpolate(
        method="time",
        limit=3,
        limit_direction="both",
    )

    metadata_columns = ["location_id", "station_name", "location", "lat", "lon", "units"]
    for column in metadata_columns:
        if column in target.columns:
            hourly[column] = target[column].dropna().iloc[0]

    hourly["parameter"] = target_pollutant
    hourly = hourly.reset_index()
    hourly["datetime_utc"] = hourly["datetime_local"].dt.tz_convert("UTC")
    return hourly


def process_raw_file(
    raw_path: Path,
    cleaned_output: Path | None = None,
    target_output: Path | None = None,
    target_pollutant: str = DEFAULT_TARGET_POLLUTANT,
) -> tuple[Path, Path]:
    ensure_directories()
    cleaned_output = cleaned_output or PROCESSED_DIR / "openaq_torino_rubino_cleaned_long.csv"
    target_output = target_output or PROCESSED_DIR / f"torino_{target_pollutant}_hourly.csv"

    cleaned = clean_raw_measurements(raw_path)
    hourly = build_target_hourly_series(cleaned, target_pollutant=target_pollutant)

    cleaned.to_csv(cleaned_output, index=False)
    hourly.to_csv(target_output, index=False)
    print(f"Saved cleaned long data to {cleaned_output}")
    print(f"Saved target hourly series to {target_output}")
    return cleaned_output, target_output


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean OpenAQ raw measurements.")
    parser.add_argument("raw_path", type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET_POLLUTANT)
    args = parser.parse_args()

    process_raw_file(args.raw_path, target_pollutant=args.target)


if __name__ == "__main__":
    main()
