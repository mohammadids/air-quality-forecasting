from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    mape_mask = np.abs(y_true) > 1
    mape = np.nan
    if mape_mask.any():
        mape = float(np.mean(np.abs(errors[mape_mask] / y_true[mape_mask])) * 100)

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def chronological_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    split_index = int(len(data) * (1 - test_size))
    if split_index <= 0 or split_index >= len(data):
        raise ValueError("Not enough rows for chronological split.")
    return data.iloc[:split_index].copy(), data.iloc[split_index:].copy()


def walk_forward_splits(
    data: pd.DataFrame,
    n_splits: int = 3,
    test_size: float = 0.15,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    split_rows = int(len(data) * test_size)
    if split_rows <= 0:
        raise ValueError("Not enough rows for walk-forward validation.")

    splits = []
    first_test_start = len(data) - split_rows * n_splits
    if first_test_start <= split_rows:
        raise ValueError("Reduce n_splits or test_size for this dataset.")

    for fold in range(n_splits):
        test_start = first_test_start + fold * split_rows
        test_end = test_start + split_rows
        train = data.iloc[:test_start].copy()
        test = data.iloc[test_start:test_end].copy()
        splits.append((train, test))

    return splits
