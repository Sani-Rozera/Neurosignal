from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_raw_signal(raw, output_path: str = "outputs/figures/raw_signal.png"):
    if raw is None:
        raise ValueError("EEG data is required for raw signal plotting.")
    data = raw.get_data()
    fig, ax = plt.subplots(figsize=(12, 4))
    t = np.arange(data.shape[1]) / raw.info["sfreq"]
    ax.plot(t, data[0], color="tab:blue", linewidth=1)
    ax.set_title("Raw EEG Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_filtered_signal(raw, output_path: str = "outputs/figures/filtered_signal.png"):
    if raw is None:
        raise ValueError("Filtered EEG data is required.")
    data = raw.get_data()
    fig, ax = plt.subplots(figsize=(12, 4))
    t = np.arange(data.shape[1]) / raw.info["sfreq"]
    ax.plot(t, data[0], color="tab:green", linewidth=1)
    ax.set_title("Filtered EEG Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_window_signal(window, output_path: str = "outputs/figures/window_signal.png"):
    signal = np.asarray(window["signal"], dtype=float)
    if signal.ndim > 1:
        signal = signal.mean(axis=0)
    sfreq = float(window["sampling_rate"])
    t = np.arange(signal.shape[0]) / sfreq
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, signal, color="tab:purple", linewidth=1)
    ax.set_title(f"EEG Window {window['window_id']}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_psd(raw, output_path: str = "outputs/figures/psd.png"):
    if raw is None:
        raise ValueError("EEG data is required for PSD plotting.")
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    freqs, psd = plt.psd(data[0], Fs=sfreq, NFFT=1024)
    plt.close('all')
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs, psd, color="tab:orange")
    for band_name, (low, high) in {
        "Delta": (0.5, 4),
        "Theta": (4, 8),
        "Alpha": (8, 13),
        "Beta": (13, 30),
        "Gamma": (30, 45),
    }.items():
        ax.axvspan(low, high, alpha=0.08)
        ax.text((low + high) / 2, ax.get_ylim()[1] * 0.9, band_name, ha="center")
    ax.set_title("Power Spectral Density")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_trends(feature_df: pd.DataFrame, output_path: str = "outputs/figures/feature_trends.png"):
    if feature_df is None or feature_df.empty:
        raise ValueError("Feature data is required for plotting.")
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for ax, metric in zip(axes, ["alpha_power", "variance", "spectral_entropy"]):
        ax.plot(feature_df["window_id"], feature_df[metric], marker="o", linewidth=1.8)
        ax.set_title(f"{metric.replace('_', ' ').title()} over Time")
        ax.set_xlabel("Window")
        ax.set_ylabel(metric.replace('_', ' ').title())
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_change_timeline(change_df: pd.DataFrame, output_path: str = "outputs/figures/change_timeline.png"):
    if change_df is None or change_df.empty:
        raise ValueError("Change detection data is required.")
    fig, ax = plt.subplots(figsize=(12, 4))
    labels = [row["status"] for _, row in change_df.iterrows()]
    ax.plot(change_df["window_id"], [0] * len(change_df), color="lightgray")
    ax.scatter(change_df["window_id"], [0] * len(change_df), c=[
        "tab:green" if x == "Normal Pattern" else "tab:orange" if x == "Possible Change" else "tab:red"
        for x in labels
    ], s=90)
    ax.set_xticks(change_df["window_id"].tolist())
    ax.set_title("Change Detection Timeline")
    ax.set_xlabel("Window")
    ax.set_yticks([])
    ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_baseline_comparison(feature_df: pd.DataFrame, baseline_summary: dict, output_path: str = "outputs/figures/baseline_comparison.png"):
    if feature_df is None or feature_df.empty:
        raise ValueError("Feature data is required for baseline comparison.")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    metrics = ["alpha_power", "variance", "spectral_entropy"]
    for ax, metric in zip(axes, metrics):
        values = feature_df[metric].tolist()
        baseline_mean = baseline_summary.get(metric, {}).get("mean", np.nan)
        ax.plot(feature_df["window_id"], values, marker="o", label="Current")
        ax.axhline(baseline_mean, color="red", linestyle="--", label="Baseline")
        ax.set_title(f"Baseline vs Current {metric.replace('_', ' ').title()}")
        ax.set_xlabel("Window")
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
