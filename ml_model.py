from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def train_isolation_forest(feature_df: pd.DataFrame, contamination: float = 0.1):
    """Train an unsupervised Isolation Forest on feature rows."""
    if feature_df is None or feature_df.empty:
        raise ValueError("Feature data is required for the anomaly model.")

    feature_columns = [
        col for col in feature_df.columns if col not in {"window_id", "start_time", "end_time"}
    ]
    x = feature_df[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()

    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(x)
    predictions = model.predict(x)

    result = feature_df.copy()
    result["ml_label"] = ["Anomaly" if p == -1 else "Normal" for p in predictions]
    result["ml_score"] = model.decision_function(x)
    return model, result


def analyze_ml_anomalies(feature_df: pd.DataFrame):
    """Return a feature-based ML anomaly result for each window."""
    model, result = train_isolation_forest(feature_df)
    return model, result[["window_id", "start_time", "end_time", "ml_label", "ml_score"]]
