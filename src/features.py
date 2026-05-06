from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import DEFAULT_TARGET_POLLUTANT, PROCESSED_DIR, ensure_directories


LAG_HOURS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
ROLLING_WINDOWS = [3, 6, 12, 24, 168]


def create_time_series_features(hourly: pd.DataFrame) -> pd.DataFrame:
    data = hourly.copy()
    data["datetime_local"] = pd.to_datetime(data["datetime_local"], utc=True).dt.tz_convert(
        "Europe/Rome"
    )
    data = data.sort_values("datetime_local").reset_index(drop=True)

    data["target_next_hour"] = data["value_model"].shift(-1)
    data["target_was_missing"] = data["was_missing"].shift(-1).fillna(True).astype(bool)
    data["current_value"] = data["value_model"]

    for lag in LAG_HOURS:
        data[f"lag_{lag}h"] = data["value_model"].shift(lag)

    for window in ROLLING_WINDOWS:
        min_periods = max(2, window // 4)
        data[f"roll_mean_{window}h"] = data["value_model"].rolling(
            window,
            min_periods=min_periods,
        ).mean()
        data[f"roll_std_{window}h"] = data["value_model"].rolling(
            window,
            min_periods=min_periods,
        ).std()

    data["previous_day_value"] = data["lag_24h"]
    data["previous_week_value"] = data["lag_168h"]
    data["hour"] = data["datetime_local"].dt.hour
    data["day_of_week"] = data["datetime_local"].dt.dayofweek
    data["month"] = data["datetime_local"].dt.month
    data["is_weekend"] = data["day_of_week"].isin([5, 6]).astype(int)
    data["day_of_year"] = data["datetime_local"].dt.dayofyear

    feature_frame = data[~data["target_was_missing"]].copy()
    feature_frame = feature_frame.dropna(subset=["target_next_hour", "current_value"])
    return feature_frame.reset_index(drop=True)


def build_feature_file(
    hourly_path: Path,
    output_path: Path | None = None,
    target_pollutant: str = DEFAULT_TARGET_POLLUTANT,
) -> Path:
    ensure_directories()
    output_path = output_path or PROCESSED_DIR / f"features_{target_pollutant}_hourly.csv"
    hourly = pd.read_csv(hourly_path)
    features = create_time_series_features(hourly)
    features.to_csv(output_path, index=False)
    print(f"Saved {len(features):,} feature rows to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build time-series features.")
    parser.add_argument("hourly_path", type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET_POLLUTANT)
    args = parser.parse_args()

    build_feature_file(args.hourly_path, target_pollutant=args.target)


if __name__ == "__main__":
    main()
