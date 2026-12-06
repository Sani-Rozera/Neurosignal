from __future__ import annotations


def create_windows(raw, window_size: float = 10.0):
    """Split EEG data into fixed-size time windows."""
    if raw is None:
        raise ValueError("EEG data is missing for windowing.")

    if window_size is None or window_size <= 0:
        raise ValueError("Window size must be greater than zero.")

    sfreq = float(raw.info.get("sfreq", 0.0))
    if sfreq <= 0:
        raise ValueError("Invalid sampling frequency.")

    samples_per_window = max(1, int(window_size * sfreq))
    signal = raw.get_data()
    windows = []

    for i in range(0, signal.shape[1], samples_per_window):
        segment = signal[:, i : i + samples_per_window]
        if segment.size == 0:
            continue
        start_time = i / sfreq
        end_time = (i + segment.shape[1]) / sfreq
        windows.append(
            {
                "window_id": len(windows) + 1,
                "start_time": start_time,
                "end_time": end_time,
                "signal": segment,
                "sampling_rate": sfreq,
            }
        )

    if not windows:
        raise ValueError("No valid windows could be created from this recording.")

    return windows
