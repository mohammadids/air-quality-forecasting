from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .config import DEFAULT_TARGET_POLLUTANT, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_directories
from .evaluation import chronological_split, regression_metrics, walk_forward_splits


DROP_COLUMNS = {
    "datetime_local",
    "datetime_utc",
    "value",
    "value_model",
    "was_missing",
    "target_next_hour",
    "target_was_missing",
    "location_id",
    "station_name",
    "location",
    "lat",
    "lon",
    "units",
    "parameter",
}


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    return [
        column
        for column in data.columns
        if column not in DROP_COLUMNS and pd.api.types.is_numeric_dtype(data[column])
    ]


def train_random_forest(
    train: pd.DataFrame,
    feature_columns: list[str],
) -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "random_forest",
                RandomForestRegressor(
                    n_estimators=180,
                    max_depth=14,
                    min_samples_leaf=4,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train[feature_columns], train["target_next_hour"])
    return model


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_model_plots(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    model: Pipeline,
    feature_columns: list[str],
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    fig, ax = plt.subplots(figsize=(9, 4.5))
    metric_order = metrics.sort_values("MAE")["model"]
    sns.barplot(data=metrics, x="model", y="MAE", order=metric_order, color="#4c78a8", ax=ax)
    ax.set_title("Model comparison on chronological test set")
    ax.set_xlabel("")
    ax.set_ylabel("MAE")
    ax.tick_params(axis="x", labelrotation=20)
    path = output_dir / "error_comparison_chart.png"
    _save(fig, path)
    created.append(path)

    fig, ax = plt.subplots(figsize=(12, 5))
    sample = predictions.tail(24 * 21)
    ax.plot(sample["datetime_local"], sample["actual"], label="Actual", linewidth=1.8)
    ax.plot(
        sample["datetime_local"],
        sample["random_forest"],
        label="Random Forest",
        linewidth=1.4,
    )
    ax.plot(sample["datetime_local"], sample["naive"], label="Naive", linewidth=1.0, alpha=0.8)
    ax.set_title("Actual vs predicted PM2.5, final three test weeks")
    ax.set_xlabel("")
    ax.set_ylabel("PM2.5 next-hour concentration")
    ax.legend(frameon=False)
    path = output_dir / "actual_vs_predicted.png"
    _save(fig, path)
    created.append(path)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    horizon = predictions.tail(24 * 7).copy()
    horizon = horizon.reset_index(drop=True)
    ax.plot(horizon.index, horizon["actual"], label="Actual", marker="o", markersize=2)
    ax.plot(horizon.index, horizon["moving_average_24h"], label="24h Moving Average")
    ax.plot(horizon.index, horizon["random_forest"], label="Random Forest")
    ax.set_title("Forecast horizon view, final test week")
    ax.set_xlabel("Hour in horizon")
    ax.set_ylabel("PM2.5")
    ax.legend(frameon=False)
    path = output_dir / "forecast_horizon_plot.png"
    _save(fig, path)
    created.append(path)

    residuals = predictions["actual"] - predictions["random_forest"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(predictions["random_forest"], residuals, s=10, alpha=0.45, color="#4c78a8")
    axes[0].axhline(0, color="#d62728", linewidth=1)
    axes[0].set_title("Residuals vs prediction")
    axes[0].set_xlabel("Predicted PM2.5")
    axes[0].set_ylabel("Residual")
    sns.histplot(residuals, bins=40, kde=True, color="#f28e2b", ax=axes[1])
    axes[1].set_title("Residual distribution")
    axes[1].set_xlabel("Actual - predicted")
    path = output_dir / "residual_plot.png"
    _save(fig, path)
    created.append(path)

    importance = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": model.named_steps["random_forest"].feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(data=importance, y="feature", x="importance", color="#59a14f", ax=ax)
    ax.set_title("Random Forest feature importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    path = output_dir / "feature_importance.png"
    _save(fig, path)
    created.append(path)

    return created


def write_model_summary(
    metrics: pd.DataFrame,
    walk_forward: pd.DataFrame,
    output_path: Path,
) -> None:
    best = metrics.sort_values("MAE").iloc[0]
    naive = metrics.loc[metrics["model"] == "naive"].iloc[0]
    improvement = (1 - best["MAE"] / naive["MAE"]) * 100

    lines = [
        "# Modeling Summary",
        "",
        "Target: next-hour PM2.5 concentration at Torino - Rubino.",
        "",
        "## Holdout Results",
        "",
        "```text",
        metrics.round(3).to_string(index=False),
        "```",
        "",
        f"Best holdout model: {best['model']} with MAE {best['MAE']:.2f}.",
        f"Improvement versus naive baseline: {improvement:.1f}% by MAE.",
        "",
        "## Walk-Forward Validation",
        "",
        "```text",
        walk_forward.round(3).to_string(index=False),
        "```",
        "",
        "The split is chronological. No random train/test split is used.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(
    feature_path: Path,
    target_pollutant: str = DEFAULT_TARGET_POLLUTANT,
) -> dict[str, Path]:
    ensure_directories()
    data = pd.read_csv(feature_path)
    data["datetime_local"] = pd.to_datetime(data["datetime_local"], utc=True).dt.tz_convert(
        "Europe/Rome"
    )
    data = data.sort_values("datetime_local").reset_index(drop=True)
    feature_columns = get_feature_columns(data)

    train, test = chronological_split(data, test_size=0.2)
    model = train_random_forest(train, feature_columns)

    predictions = pd.DataFrame(
        {
            "datetime_local": test["datetime_local"],
            "actual": test["target_next_hour"].to_numpy(),
            "naive": test["current_value"].to_numpy(),
            "moving_average_24h": test["roll_mean_24h"].fillna(test["current_value"]).to_numpy(),
            "random_forest": model.predict(test[feature_columns]),
        }
    )

    metric_rows = []
    for model_name in ["naive", "moving_average_24h", "random_forest"]:
        row = {"model": model_name}
        row.update(regression_metrics(predictions["actual"], predictions[model_name]))
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows).sort_values("MAE")

    walk_rows = []
    for fold, (fold_train, fold_test) in enumerate(walk_forward_splits(data), start=1):
        fold_model = train_random_forest(fold_train, feature_columns)
        fold_pred = fold_model.predict(fold_test[feature_columns])
        row = {"fold": fold, "model": "random_forest"}
        row.update(regression_metrics(fold_test["target_next_hour"], fold_pred))
        walk_rows.append(row)
    walk_forward = pd.DataFrame(walk_rows)

    model_path = MODELS_DIR / "best_model.joblib"
    predictions_path = Path(feature_path).parent / f"model_predictions_{target_pollutant}.csv"
    metrics_path = REPORTS_DIR / "model_metrics.csv"
    summary_path = REPORTS_DIR / "model_summary.md"

    joblib.dump(model, model_path)
    predictions.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    write_model_summary(metrics, walk_forward, summary_path)
    create_model_plots(predictions, metrics, model, feature_columns)

    print(f"Saved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved predictions to {predictions_path}")
    return {
        "model": model_path,
        "best_model": model_path,
        "predictions": predictions_path,
        "metrics": metrics_path,
        "summary": summary_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate forecasting models.")
    parser.add_argument("feature_path", type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET_POLLUTANT)
    args = parser.parse_args()

    train_and_evaluate(args.feature_path, target_pollutant=args.target)


if __name__ == "__main__":
    main()
