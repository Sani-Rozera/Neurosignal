from __future__ import annotations

from pathlib import Path
from typing import Iterable, List


FEATURE_COLUMNS = [
    "mean",
    "variance",
    "std",
    "rms",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "shannon_entropy",
    "spectral_entropy",
]


def find_edf_files(directory: str) -> list[str]:
    """Return EDF files in a directory sorted by filename."""
    path = Path(directory)
    if not path.exists():
        return []
    return sorted(str(p) for p in path.glob("*.edf") if p.is_file())


def ensure_output_dirs() -> None:
    """Create output folders used for plots and result tables."""
    for folder in ["outputs/figures", "outputs/results", "models"]:
        Path(folder).mkdir(parents=True, exist_ok=True)


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def format_time(seconds: float) -> str:
    minutes, secs = divmod(float(seconds), 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{secs:05.2f}"


def format_result_message(status: str, changed_features: Iterable[str] | None = None) -> str:
    features = list(changed_features or [])
    if not features:
        return f"Status: {status}. No major feature changes were observed."
    return f"Status: {status}. Changed features: {', '.join(features)}."


def validate_numeric_value(value, default: float = 0.0) -> float:
    if value is None or value != value:
        return float(default)
    try:
        numeric = float(value)
        if numeric == float("inf") or numeric == float("-inf"):
            return float(default)
        return numeric
    except (TypeError, ValueError):
        return float(default)
