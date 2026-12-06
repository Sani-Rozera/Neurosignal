from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rms(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def compute_shannon_entropy(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    arr = np.abs(arr)
    total = np.sum(arr)
    if total <= 0:
        return 0.0
    probs = arr / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_spectral_entropy(values, sfreq):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or sfreq <= 0:
        return 0.0
    magnitudes = np.abs(np.fft.rfft(arr))
    if np.sum(magnitudes) == 0:
        return 0.0
    probs = magnitudes / np.sum(magnitudes)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def bandpower_from_segment(data, sfreq):
    if data.size == 0:
        return {"delta": 0.0, "theta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0}

    arr = np.asarray(data, dtype=float)
    if arr.ndim > 1:
        arr = arr.flatten()

    freqs = np.fft.rfftfreq(arr.size, 1.0 / sfreq)
    power = np.abs(np.fft.rfft(arr)) ** 2
    band_ranges = {
        "delta": (0.5, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "gamma": (30.0, 45.0),
    }

    result = {}
    for band, (low, high) in band_ranges.items():
        mask = (freqs >= low) & (freqs <= high)
        if np.any(mask):
            result[band] = float(power[mask].sum())
        else:
            result[band] = 0.0
    return result


def extract_window_features(windows, sfreq):
    rows = []
    for window in windows:
        signal = np.asarray(window["signal"], dtype=float)
        if signal.ndim > 1:
            signal = signal.mean(axis=0)

        mean_value = float(np.mean(signal))
        variance = float(np.var(signal))
        std_value = float(np.std(signal))
        rms_value = compute_rms(signal)
        band_power = bandpower_from_segment(signal, sfreq)
        shannon = compute_shannon_entropy(signal)
        spectral = compute_spectral_entropy(signal, sfreq)

        rows.append(
            {
                "window_id": window["window_id"],
                "start_time": round(float(window["start_time"]), 3),
                "end_time": round(float(window["end_time"]), 3),
                "mean": mean_value,
                "variance": variance,
                "std": std_value,
                "rms": rms_value,
                "delta_power": band_power["delta"],
                "theta_power": band_power["theta"],
                "alpha_power": band_power["alpha"],
                "beta_power": band_power["beta"],
                "gamma_power": band_power["gamma"],
                "shannon_entropy": shannon,
                "spectral_entropy": spectral,
            }
        )

    feature_df = pd.DataFrame(rows)
    if feature_df.empty:
        raise ValueError("No features could be extracted from the EEG windows.")
    return feature_df


def extract_features(raw, windows):
    """Extract EEG features for each time window."""
    if raw is None:
        raise ValueError("EEG data is missing.")
    sfreq = float(raw.info.get("sfreq", 0.0))
    if sfreq <= 0:
        raise ValueError("Sampling frequency is invalid.")
    return extract_window_features(windows, sfreq)
