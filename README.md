# Smart Building Occupancy Detection & Forecasting using IoT Sensor Data

**AAI-530 Final Project** | UCI Occupancy Detection Dataset (ID 357)

## Overview

This project implements an IoT-based smart building occupancy detection and CO2 forecasting system using real sensor data from the UCI Machine Learning Repository.

- **Model 1:** Deep Learning (Fully Connected NN) for Occupancy Classification (0/1)
- **Model 2:** LSTM for CO2 Time Series Forecasting (15 minutes ahead)

## Dataset

- **Source:** [UCI Occupancy Detection](https://archive.ics.uci.edu/ml/datasets/Occupancy+Detection+) (ID 357)
- **Sensors:** Temperature (°C), Humidity (%), Light (Lux), CO2 (ppm), Humidity Ratio
- **Target:** Occupancy (binary), CO2 (for forecasting)
- **Files:** `datatraining.txt`, `datatest.txt`, `datatest2.txt`

## Project Structure

```
/
├── data/
│   └── occupancy+detection/    # UCI dataset files
├── notebooks/
│   ├── eda.ipynb              # Exploratory analysis & visualizations
│   ├── model1_classification.ipynb  # NN occupancy classifier
│   └── model2_lstm_timeseries.ipynb # LSTM CO2 forecasting
├── src/
│   ├── preprocessing.py      # Data loading & preprocessing
│   └── models.py             # NN & LSTM model definitions
├── outputs/                   # Generated plots, models, CSV for Tableau
├── requirements.txt
└── README.md
```

## Setup (Conda)

```bash
# Activate conda environment
conda activate usd-aai

# Install dependencies (if not already)
pip install -r requirements.txt

# Or create environment from scratch
conda create -n usd-aai python=3.10
conda activate usd-aai
pip install -r requirements.txt
```

## How to Run

### Option 1: Standalone script (recommended – no Jupyter)

```bash
conda activate usd-aai
cd /path/to/Final_Project
python scripts/run_models.py
```

Runs EDA, Model 1, and Model 2 in one go. Outputs are written to `outputs/`.

### Option 2: Run all notebooks

```bash
conda activate usd-aai
./run_all.sh
# or: python scripts/run_all.py
```

### Option 3: Interactive Jupyter

```bash
conda activate usd-aai
jupyter notebook notebooks/
```

## Model Descriptions

### Model 1: Occupancy Classifier
- **Architecture:** Input(5-10) → Dense(64, relu) → Dense(32, relu) → Dense(1, sigmoid)
- **Loss:** Binary Crossentropy
- **Metrics:** Accuracy, Precision, Recall, Confusion Matrix, ROC-AUC

### Model 2: CO2 LSTM
- **Architecture:** LSTM(50) → Dropout(0.2) → Dense(1)
- **Task:** Forecast CO2 level 15 minutes ahead
- **Metrics:** RMSE, MAE

## Tableau Dashboard

Use the following CSV files from `outputs/` for your Tableau dashboard:

- `eda_processed_data.csv` - Full processed dataset
- `model1_occupancy_predictions.csv` - Predicted vs Actual Occupancy
- `model2_co2_predictions.csv` - Actual vs Predicted CO2

## License

Educational use - AAI-530 Final Project.
