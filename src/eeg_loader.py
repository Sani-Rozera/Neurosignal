from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pandas as pd

import mne


def load_eeg(file_path: str):
    """Load an EDF file using MNE and return a Raw object."""
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError("EDF file not found.")

    try:
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    except Exception as exc:
        raise ValueError(f"Unable to load this EEG file: {exc}") from exc

    if raw is None:
        raise ValueError("The EDF file could not be opened.")

    if raw.n_times <= 0:
        raise ValueError("The recording is empty.")

    signal_data = raw.get_data()
    if signal_data.size == 0:
        raise ValueError("The recording contains no EEG samples.")

    return raw


def detect_signal_columns(file_name: str, file_bytes: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Read a delimited text recording and identify columns containing numbers."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".csv", ".txt"}:
        raise ValueError("Only CSV and TXT files can be read as delimited text data.")

    try:
        frame = pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")
        numeric_columns = [
            column
            for column in frame.columns
            if pd.to_numeric(frame[column], errors="coerce").notna().sum() > 0
        ]
        signal_columns = [
            column
            for column in numeric_columns
            if str(column).strip().lower() not in {"time", "timestamp", "sample", "index"}
        ]
        numeric_columns = signal_columns or numeric_columns
        if not numeric_columns:
            frame = pd.read_csv(BytesIO(file_bytes), sep=None, engine="python", header=None)
            frame.columns = [f"Channel {index + 1}" for index in range(frame.shape[1])]
            numeric_columns = list(frame.columns)
    except Exception as exc:
        raise ValueError(f"Unable to read the {suffix[1:].upper()} file: {exc}") from exc

    return frame, numeric_columns


def load_text_eeg(
    file_name: str,
    file_bytes: bytes,
    channel_columns: list[str],
    sampling_frequency: float,
):
    """Convert selected CSV/TXT numeric columns into an MNE Raw object."""
    if not channel_columns:
        raise ValueError("Select at least one numeric column as an EEG channel.")
    if sampling_frequency is None or not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("Sampling frequency must be a positive number.")

    frame, _ = detect_signal_columns(file_name, file_bytes)
    missing = [column for column in channel_columns if column not in frame.columns]
    if missing:
        raise ValueError("The selected EEG columns are no longer available in the uploaded file.")

    signal_frame = frame[channel_columns].apply(pd.to_numeric, errors="coerce")
    signal_frame = signal_frame.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if signal_frame.shape[0] < 2:
        raise ValueError("The file does not contain enough valid numeric EEG samples for analysis.")
    if signal_frame.shape[1] == 0:
        raise ValueError("The file does not contain valid EEG channels.")

    data = signal_frame.to_numpy(dtype=float).T
    if not np.isfinite(data).all() or np.nanstd(data) == 0:
        raise ValueError("The selected EEG data must contain finite, varying signal values.")

    info = mne.create_info(
        ch_names=[str(column) for column in channel_columns],
        sfreq=float(sampling_frequency),
        ch_types=["eeg"] * len(channel_columns),
    )
    return mne.io.RawArray(data, info, verbose=False)


def load_uploaded_eeg(
    file_name: str,
    file_bytes: bytes,
    channel_columns: list[str] | None = None,
    sampling_frequency: float | None = None,
):
    """Load a user upload while rejecting unsupported or non-signal files."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".edf", ".csv", ".txt"}:
        raise ValueError(
            "This file cannot be analyzed as EEG data. Please upload a supported EEG recording such as EDF, CSV, or TXT."
        )
    if not file_bytes:
        raise ValueError("The uploaded file is empty. Please upload a valid EEG recording.")

    if suffix == ".edf":
        import tempfile

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as temporary_file:
                temporary_file.write(file_bytes)
                temporary_path = temporary_file.name
            return load_eeg(temporary_path)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    return load_text_eeg(file_name, file_bytes, channel_columns or [], sampling_frequency or 0.0)


def get_eeg_info(raw):
    """Return useful summary information for an EEG recording."""
    if raw is None:
        raise ValueError("EEG data is missing.")

    sfreq = float(raw.info.get("sfreq", 0.0))
    duration = float(raw.n_times / sfreq) if sfreq > 0 else 0.0

    return {
        "n_channels": int(raw.info.get("nchan", 0)),
        "channel_names": list(raw.ch_names),
        "sampling_frequency": sfreq,
        "recording_duration": duration,
    }
