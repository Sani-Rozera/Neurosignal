from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
# okay now i will not look at ..., i will not talk about ... and specially i will not think about ... 
from src.baseline import calculate_baseline
from src.change_detection import detect_changes
from src.eeg_loader import detect_signal_columns, get_eeg_info, load_eeg, load_uploaded_eeg
from src.features import extract_features
from src.ml_model import analyze_ml_anomalies
from src.preprocessing import preprocess_eeg
from src.utils import ensure_output_dirs, find_edf_files, format_time
from src.visualization import (
    plot_baseline_comparison,
    plot_change_timeline,
    plot_feature_trends,
    plot_filtered_signal,
    plot_psd,
    plot_raw_signal,
    plot_window_signal,
)
from src.windowing import create_windows
 

st.set_page_config(page_title="NeuroSignal", page_icon="🧠", layout="wide")


def safe_session_get(key: str, default):
    return st.session_state.get(key, default)


def load_and_analyze(
    file_name: str,
    low_freq: float,
    high_freq: float,
    notch_freq: float,
    window_size: float,
    threshold: float,
    baseline_windows: int,
    file_bytes: bytes | None = None,
    channel_columns: list[str] | None = None,
    sampling_frequency: float | None = None,
):
    if file_bytes is None:
        file_path = str(Path(__file__).resolve().parent / file_name)
        raw = load_eeg(file_path)
    else:
        raw = load_uploaded_eeg(file_name, file_bytes, channel_columns, sampling_frequency)
    info = get_eeg_info(raw)
    filtered = preprocess_eeg(raw, low_freq=low_freq, high_freq=high_freq, notch_freq=notch_freq)
    windows = create_windows(filtered, window_size=window_size)
    feature_df = extract_features(filtered, windows)
    baseline = calculate_baseline(feature_df, number_of_baseline_windows=baseline_windows)
    change_df = detect_changes(feature_df, baseline["summary"], threshold=threshold)
    model, ml_df = analyze_ml_anomalies(feature_df)

    st.session_state["raw"] = raw
    st.session_state["filtered"] = filtered
    st.session_state["windows"] = windows
    st.session_state["feature_df"] = feature_df
    st.session_state["baseline"] = baseline
    st.session_state["change_df"] = change_df
    st.session_state["ml_df"] = ml_df

    return raw, info, filtered, windows, feature_df, baseline, change_df, ml_df


ensure_output_dirs()

st.title("NeuroSignal")
st.caption("Early Change Detection in Brain Signals")
st.subheader("Educational & Research EEG Analysis")

with st.sidebar:
    st.header("EEG Recording")
    uploaded_file = st.file_uploader("Upload EEG recording")
    detection_files = find_edf_files(str(Path(__file__).resolve().parent))
    available_files = [Path(path).name for path in detection_files]
    selected_file = st.selectbox("Select CHB-MIT example EDF", available_files or ["No EDF files found"], index=0)

    uploaded_channels = None
    uploaded_sampling_frequency = None
    if uploaded_file is not None and Path(uploaded_file.name).suffix.lower() in {".csv", ".txt"}:
        try:
            uploaded_frame, detected_columns = detect_signal_columns(uploaded_file.name, uploaded_file.getvalue())
            st.caption(f"Detected {len(detected_columns)} numeric column(s) in {uploaded_file.name}.")
            uploaded_channels = st.multiselect(
                "EEG channel columns",
                options=list(uploaded_frame.columns),
                default=detected_columns,
            )
            uploaded_sampling_frequency = st.number_input(
                "Sampling frequency (Hz)", min_value=0.1, value=256.0, step=1.0,
                help="Enter the sampling frequency for this CSV/TXT recording.",
            )
        except ValueError as exc:
            st.error(str(exc))

    window_size = st.slider("Window size (seconds)", min_value=5, max_value=60, value=10, step=5)
    low_freq = st.slider("Low frequency (Hz)", min_value=0.1, max_value=10.0, value=0.5, step=0.1)
    high_freq = st.slider("High frequency (Hz)", min_value=5.0, max_value=80.0, value=40.0, step=1.0)
    notch_freq = st.slider("Notch filter (Hz)", min_value=0.0, max_value=60.0, value=50.0, step=1.0)
    detection_threshold = st.slider("Detection threshold", min_value=1.0, max_value=6.0, value=2.5, step=0.1)
    baseline_windows = st.slider("Number of baseline windows", min_value=1, max_value=10, value=3, step=1)

if uploaded_file is None and selected_file == "No EDF files found":
    st.warning("No EDF files were found in the project folder.")
    st.stop()

analysis_file_name = uploaded_file.name if uploaded_file is not None else selected_file
analysis_bytes = uploaded_file.getvalue() if uploaded_file is not None else None

try:
    raw, info, filtered, windows, feature_df, baseline, change_df, ml_df = load_and_analyze(
        analysis_file_name,
        low_freq=low_freq,
        high_freq=high_freq,
        notch_freq=notch_freq,
        window_size=window_size,
        threshold=detection_threshold,
        baseline_windows=baseline_windows,
        file_bytes=analysis_bytes,
        channel_columns=uploaded_channels,
        sampling_frequency=uploaded_sampling_frequency,
    )
except Exception as exc:
    error_message = str(exc)
    if error_message.startswith("This file cannot be analyzed as EEG data."):
        st.error(error_message)
    else:
        st.error(f"Unable to analyze {analysis_file_name}. Please upload a valid EEG recording.\n{error_message}")
    st.stop()

with st.container():
    st.subheader("1. EEG Recording Information")
    cols = st.columns(4)
    cols[0].metric("File Name", analysis_file_name)
    cols[1].metric("Number of Channels", info["n_channels"])
    cols[2].metric("Sampling Frequency", f"{info['sampling_frequency']:.2f} Hz")
    cols[3].metric("Recording Duration", f"{info['recording_duration']:.2f} s")

st.subheader("2. Raw EEG")
raw_path = plot_raw_signal(raw)
st.image(raw_path)

st.subheader("3. Filtered EEG")
filtered_path = plot_filtered_signal(filtered)
st.image(filtered_path)

st.subheader("4. Frequency Analysis")
psd_path = plot_psd(raw)
st.image(psd_path)

st.subheader("5. EEG Features")
feature_display = feature_df.copy()
feature_display.columns = [
    "Window",
    "Start Time",
    "End Time",
    "Mean",
    "Variance",
    "STD",
    "RMS",
    "Delta Power",
    "Theta Power",
    "Alpha Power",
    "Beta Power",
    "Gamma Power",
    "Shannon Entropy",
    "Spectral Entropy",
]
st.dataframe(feature_display, use_container_width=True)

st.subheader("6. Feature Trends")
trend_path = plot_feature_trends(feature_df)
st.image(trend_path)

st.subheader("7. Baseline")
st.write("Baseline/reference windows used for comparison. These values are not medically normal values.")
if "summary" in baseline:
    baseline_metrics = baseline["summary"]
    for metric in ["variance", "alpha_power", "spectral_entropy"]:
        if metric in baseline_metrics:
            st.write(f"{metric.replace('_', ' ').title()}: {baseline_metrics[metric]['mean']:.6f}")

st.subheader("8. Change Detection")
change_display = change_df[["window_id", "status", "change_level", "changed_features"]].copy()
change_display = change_display.rename(columns={
    "window_id": "Window",
    "status": "Status",
    "change_level": "Change Level",
    "changed_features": "Changed Features",
})
change_display["Changed Features"] = change_display["Changed Features"].apply(lambda x: ", ".join(x) if isinstance(x, list) else "None")
st.dataframe(change_display, use_container_width=True)

st.subheader("9. Change Timeline")
change_timeline_path = plot_change_timeline(change_df)
st.image(change_timeline_path)

most_changed = change_df["changed_features"].explode().value_counts()
if not most_changed.empty:
    top_features = most_changed.head(3).index.tolist()
else:
    top_features = []

significant_windows = change_df[change_df["status"] != "Normal Pattern"]
if not significant_windows.empty:
    detected_window = significant_windows.iloc[0]
    st.subheader("10. Explainable Result")
    st.write(f"Signal change detected in Window {detected_window['window_id']}.")
    changed = detected_window["changed_features"]
    st.write("Main changed features:")
    for feature in changed[:5]:
        st.write(f"• {feature.replace('_', ' ').title()} changed compared with the baseline reference.")
    st.write("This indicates a measurable change in the signal features compared with the selected reference windows. This does not constitute a medical diagnosis.")

st.subheader("11. ML/Anomaly Result")
ml_display = ml_df.copy()
ml_string = ml_display.iloc[0]["ml_label"] if not ml_display.empty else "Normal"
if not ml_display.empty:
    st.write(f"Window {ml_display.iloc[0]['window_id']}: Result: {ml_display.iloc[0]['ml_label']} according to the feature-based model")
st.write("This is a computational anomaly result, not a medical diagnosis.")

st.subheader("12. Final Summary")
changed_windows_count = int((change_df["status"] != "Normal Pattern").sum())
status_summary = "Signal pattern changes detected" if changed_windows_count > 0 else "No significant feature changes detected"
st.write(f"Recording analyzed: {analysis_file_name}")
st.write(f"Windows analyzed: {len(feature_df)}")
st.write(f"Changed windows: {changed_windows_count}")
st.write(f"Most frequently changed features: {', '.join(top_features) if top_features else 'None detected'}")
st.write(f"Analysis status: {status_summary}")
st.write("Educational use only. This analysis is for research and learning, not medical diagnosis.")

st.caption("Medical/research disclaimer: This project is an educational EEG analysis tool for research and learning. It does not diagnose or treat medical conditions, and no clinical interpretation should be made from these results.")
