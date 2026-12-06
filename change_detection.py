from __future__ import annotations

import numpy as np
import pandas as pd


def classify_change(z_score: float, threshold: float = 2.5):
    if np.isnan(z_score):
        return "Normal Pattern", "Low"
    if abs(z_score) >= threshold:
        return "Significant Change", "High"
    if abs(z_score) >= threshold / 2:
        return "Possible Change", "Medium"
    return "Normal Pattern", "Low"


def detect_changes(feature_df: pd.DataFrame, baseline_summary: dict, threshold: float = 2.5):
    """Compare each window with a baseline using z-scores."""
    if feature_df is None or feature_df.empty:
        raise ValueError("Feature data is missing for change detection.")
    if not baseline_summary:
        raise ValueError("Baseline summary missing.")

    results = []
    for _, row in feature_df.iterrows():
        changed_features = []
        max_abs_z = 0.0
        status = "Normal Pattern"
        level = "Low"

        for feature, stats in baseline_summary.items():
            if feature in {"window_id", "start_time", "end_time"}:
                continue
            mean_value = float(stats["mean"])
            std_value = float(stats["std"])
            current_value = float(row.get(feature, 0.0))

            if std_value <= 0:
                z_score = 0.0
            else:
                z_score = (current_value - mean_value) / std_value

            if abs(z_score) >= threshold / 2:
                changed_features.append(feature)
            max_abs_z = max(max_abs_z, abs(z_score))

        if changed_features:
            if max_abs_z >= threshold:
                status = "Significant Change"
                level = "High"
            else:
                status = "Possible Change"
                level = "Medium"

        results.append(
            {
                "window_id": int(row["window_id"]),
                "start_time": float(row["start_time"]),
                "end_time": float(row["end_time"]),
                "status": status,
                "change_level": level,
                "changed_features": changed_features,
                "max_abs_z": max_abs_z,
            }
        )

    return pd.DataFrame(results)
