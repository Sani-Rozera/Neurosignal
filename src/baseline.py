from __future__ import annotations

import pandas as pd


def calculate_baseline(feature_df: pd.DataFrame, number_of_baseline_windows: int = 3):
    """Compute a simple baseline/reference summary over the first windows."""
    if feature_df is None or feature_df.empty:
        raise ValueError("Feature data is missing for baseline calculation.")

    if number_of_baseline_windows is None or number_of_baseline_windows <= 0:
        number_of_baseline_windows = min(3, len(feature_df))

    n_windows = min(int(number_of_baseline_windows), len(feature_df))
    baseline_df = feature_df.head(n_windows).copy()

    baseline_summary = {}
    for column in baseline_df.columns:
        if column in {"window_id", "start_time", "end_time"}:
            continue
        baseline_summary[column] = {
            "mean": float(baseline_df[column].mean()),
            "std": float(baseline_df[column].std(ddof=0)),
        }

    return {
        "baseline_windows": n_windows,
        "baseline_df": baseline_df,
        "summary": baseline_summary,
    }
