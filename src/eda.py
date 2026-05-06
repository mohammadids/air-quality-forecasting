from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import DEFAULT_TARGET_POLLUTANT, FIGURES_DIR, ensure_directories


PALETTE = {
    "pm25": "#3b7ddd",
    "pm10": "#f28e2b",
    "no2": "#59a14f",
    "o3": "#af7aa1",
}


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_eda_figures(
    cleaned_long_path: Path,
    hourly_target_path: Path,
    output_dir: Path = FIGURES_DIR,
    target_pollutant: str = DEFAULT_TARGET_POLLUTANT,
) -> list[Path]:
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    cleaned = pd.read_csv(cleaned_long_path)
    hourly = pd.read_csv(hourly_target_path)
    cleaned["datetime_local"] = pd.to_datetime(cleaned["datetime_local"], utc=True).dt.tz_convert(
        "Europe/Rome"
    )
    hourly["datetime_local"] = pd.to_datetime(hourly["datetime_local"], utc=True).dt.tz_convert(
        "Europe/Rome"
    )

    created: list[Path] = []

    daily = (
        cleaned.set_index("datetime_local")
        .groupby("parameter")["value"]
        .resample("D")
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    for pollutant, group in daily.groupby("parameter"):
        ax.plot(
            group["datetime_local"],
            group["value"],
            label=pollutant.upper().replace("PM25", "PM2.5"),
            linewidth=1.4,
            color=PALETTE.get(pollutant),
        )
    ax.set_title("Daily pollutant levels at Torino - Rubino")
    ax.set_xlabel("")
    ax.set_ylabel("Concentration")
    ax.legend(ncol=4, frameon=False)
    path = output_dir / "pollution_over_time.png"
    _save(fig, path)
    created.append(path)

    fig, ax = plt.subplots(figsize=(12, 3.8))
    missing_by_week = (
        hourly.assign(week=hourly["datetime_local"].dt.to_period("W").astype(str))
        .groupby("week")["was_missing"]
        .mean()
        .mul(100)
        .reset_index()
    )
    sns.barplot(data=missing_by_week, x="week", y="was_missing", color="#d95f02", ax=ax)
    ax.set_title("Missing hourly PM2.5 readings by week")
    ax.set_xlabel("")
    ax.set_ylabel("Missing readings (%)")
    ax.tick_params(axis="x", labelrotation=90, labelsize=6)
    path = output_dir / "missing_data_patterns.png"
    _save(fig, path)
    created.append(path)

    target = cleaned[cleaned["parameter"] == target_pollutant].copy()
    target["hour"] = target["datetime_local"].dt.hour
    target["day_of_week"] = target["datetime_local"].dt.day_name()
    target["month"] = target["datetime_local"].dt.month_name()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.lineplot(data=target, x="hour", y="value", estimator="mean", errorbar=None, ax=axes[0])
    axes[0].set_title("Average by hour")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("PM2.5")

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sns.barplot(
        data=target,
        x="day_of_week",
        y="value",
        order=day_order,
        color="#4c78a8",
        ax=axes[1],
    )
    axes[1].set_title("Average by day of week")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", labelrotation=45)

    month_order = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    sns.barplot(
        data=target,
        x="month",
        y="value",
        order=month_order,
        color="#59a14f",
        ax=axes[2],
    )
    axes[2].set_title("Average by month")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("")
    axes[2].tick_params(axis="x", labelrotation=70)
    path = output_dir / "daily_weekly_monthly_trends.png"
    _save(fig, path)
    created.append(path)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(target["value"], bins=45, kde=True, color="#3b7ddd", ax=ax)
    ax.set_title("PM2.5 value distribution")
    ax.set_xlabel("PM2.5 concentration")
    path = output_dir / "pollutant_distribution.png"
    _save(fig, path)
    created.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=target, y="value", color="#f28e2b", ax=axes[0])
    axes[0].set_title("Outlier check")
    axes[0].set_ylabel("PM2.5")
    rolling = hourly.set_index("datetime_local")["value"].rolling(24 * 7).mean()
    axes[1].plot(hourly["datetime_local"], hourly["value"], color="#a0a0a0", linewidth=0.5)
    axes[1].plot(rolling.index, rolling.values, color="#d62728", linewidth=1.6)
    axes[1].set_title("Hourly readings and 7-day rolling mean")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("PM2.5")
    path = output_dir / "outlier_detection.png"
    _save(fig, path)
    created.append(path)

    heatmap_data = target.pivot_table(
        index=target["datetime_local"].dt.month,
        columns=target["datetime_local"].dt.hour,
        values="value",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(heatmap_data, cmap="mako_r", ax=ax)
    ax.set_title("Seasonal hourly pattern for PM2.5")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Month")
    path = output_dir / "seasonal_patterns.png"
    _save(fig, path)
    created.append(path)

    fig, ax = plt.subplots(figsize=(8, 5))
    comparison = daily.pivot(index="datetime_local", columns="parameter", values="value")
    sns.heatmap(comparison.corr(), annot=True, cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation between daily pollutants")
    path = output_dir / "pollutant_comparison.png"
    _save(fig, path)
    created.append(path)

    print(f"Saved {len(created)} EDA figures to {output_dir}")
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Create EDA figures.")
    parser.add_argument("cleaned_long_path", type=Path)
    parser.add_argument("hourly_target_path", type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET_POLLUTANT)
    args = parser.parse_args()

    create_eda_figures(
        args.cleaned_long_path,
        args.hourly_target_path,
        target_pollutant=args.target,
    )


if __name__ == "__main__":
    main()
