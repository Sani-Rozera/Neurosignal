from __future__ import annotations


def preprocess_eeg(raw, low_freq: float = 0.5, high_freq: float = 40.0, notch_freq: float = 50.0):
    """Apply a simple filtering pipeline to EEG data."""
    if raw is None:
        raise ValueError("EEG data is missing for preprocessing.")

    if low_freq is None or low_freq <= 0:
        low_freq = 0.5
    nyquist = float(raw.info["sfreq"]) / 2.0
    if nyquist <= low_freq:
        raise ValueError("Sampling frequency is too low for the selected low-pass filter.")
    if high_freq is None or high_freq <= low_freq:
        high_freq = min(40.0, nyquist - 0.1)
    else:
        high_freq = min(float(high_freq), nyquist - 0.1)
    if notch_freq is None:
        notch_freq = 0.0

    try:
        filtered = raw.copy().filter(
            l_freq=low_freq,
            h_freq=high_freq,
            fir_design="firwin",
            verbose=False,
        )

        if float(notch_freq) > 0 and raw.info["sfreq"] > 2 * float(notch_freq):
            filtered.notch_filter(
                freqs=[float(notch_freq)],
                fir_design="firwin",
                verbose=False,
            )

        return filtered
    except Exception as exc:
        raise ValueError(f"Filtering failed: {exc}") from exc
