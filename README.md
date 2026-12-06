# NeuroSignal

## Project
NeuroSignal is a beginner-friendly EEG analysis application built with Python, MNE, Pandas, and Streamlit. It helps users load a real EDF recording, preprocess the signal, split it into time windows, extract features, compare those features with a baseline/reference window group, and visualize signal changes over time.

## Problem
EEG recordings are large and complex. A raw brain signal contains many patterns that are hard to interpret without processing and summarization. This project helps make the signal easier to study by converting it into meaningful windows and features that can be compared over time.

## Objective
The objective of this project is to detect changes in EEG signal patterns over time using transparent, interpretable statistics. It is designed for educational and research exploration rather than medical diagnosis.

## Dataset
CHB-MIT scalp EEG recordings stored as EDF files remain available as example/reference data. The application also accepts user-uploaded EDF, CSV, and TXT recordings. EDF files are read with MNE; CSV/TXT files require selecting numeric EEG columns and entering their sampling frequency when it is not present in the file.

## Available Files
The application automatically looks for these EDF files in the same folder as app.py:

- chb01_01.edf
- chb01_02.edf
- chb01_03.edf
- chb01_04.edf
- chb01_05.edf
- chb01_06.edf
- chb01_07.edf
- chb01_08.edf
- chb01_09.edf
- chb01_10.edf

## Workflow
Upload or select an EDF file
↓
File validation
↓
EEG Loading
↓
Preprocessing
↓
Time Windows
↓
Feature Extraction
↓
Baseline
↓
Change Detection
↓
ML/Anomaly Analysis
↓
Explanation
↓
Visualization
↓
Streamlit Dashboard

## Installation
```bash
python -m venv venv
```

On Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running
```bash
python -m streamlit run app.py
```

## File-by-file explanation
- app.py: main Streamlit dashboard and orchestration layer.
- src/__init__.py: package marker for the source folder.
- src/eeg_loader.py: loads EDF recordings with MNE and returns EEG metadata.
- src/preprocessing.py: applies filtering to reduce unwanted frequency components.
- src/windowing.py: divides the recording into equal time windows.
- src/features.py: extracts time, frequency, and complexity features from each window.
- src/baseline.py: calculates reference statistics from the first selected windows.
- src/change_detection.py: compares each window with the baseline using z-score logic.
- src/ml_model.py: trains an unsupervised Isolation Forest model on the extracted features.
- src/visualization.py: creates graphs and plots for the dashboard.
- src/utils.py: helper functions such as file detection and validation.

## Medical limitation
This project is not a medical diagnosis system. It is an educational and research tool designed to explore EEG signal changes in a transparent and explainable way. The results should never be used as clinical advice.

## Live link: 
https://neurosignal-cl4xn8cajv5ssmmn4zvx9e.streamlit.app/

## License
Educational use only.
