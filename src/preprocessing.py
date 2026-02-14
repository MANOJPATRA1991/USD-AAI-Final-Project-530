"""
Data preprocessing module for Occupancy Detection dataset.
UCI Machine Learning Repository - Occupancy Detection (ID 357)
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


# Default data directory (relative to project root)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "occupancy+detection"


def _get_data_path(data_dir: Path) -> Path:
    """Resolve data directory path."""
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    return Path(data_dir)


def load_occupancy_data(data_dir: Path = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load UCI Occupancy Detection dataset.

    Dataset has 3 files: datatraining.txt, datatest.txt, datatest2.txt
    Columns: date, Temperature, Humidity, Light, CO2, HumidityRatio, Occupancy

    Returns:
        Tuple of (train_df, test_df, test2_df)
    """
    base_path = _get_data_path(data_dir)

    def _load_file(filename: str) -> pd.DataFrame:
        filepath = base_path / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        # UCI format: first column is row index
        df = pd.read_csv(filepath, index_col=0)
        # Ensure date column is parsed
        date_col = "date" if "date" in df.columns else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        return df

    train_df = _load_file("datatraining.txt")
    test_df = _load_file("datatest.txt")
    test2_df = _load_file("datatest2.txt")

    return train_df, test_df, test2_df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names from UCI format (pass-through if already correct)."""
    return df.copy()


def preprocess_for_classification(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str] = None,
    target_col: str = "Occupancy",
) -> tuple:
    """
    Preprocess data for occupancy classification (Model 1).

    Steps:
    - Convert timestamp to datetime
    - Handle missing values
    - Feature engineering: hour_of_day, rolling averages, lag features
    - Scale features

    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
        df = _normalize_columns(df)
        df = df.copy()
        date_col = "date"
        if date_col not in df.columns:
            date_col = df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        # Feature engineering
        df["hour"] = df[date_col].dt.hour
        df["rolling_co2_3"] = df["CO2"].rolling(3, min_periods=1).mean()
        df["rolling_light_3"] = df["Light"].rolling(3, min_periods=1).mean()
        df["co2_lag1"] = df["CO2"].shift(1).bfill()
        df["light_lag1"] = df["Light"].shift(1).bfill()
        return df

    train_df = _prepare_df(train_df)
    test_df = _prepare_df(test_df)

    if feature_cols is None:
        feature_cols = [
            "Temperature",
            "Humidity",
            "Light",
            "CO2",
            "HumidityRatio",
            "hour",
            "rolling_co2_3",
            "rolling_light_3",
            "co2_lag1",
            "light_lag1",
        ]

    available = [c for c in feature_cols if c in train_df.columns]
    X_train = train_df[available].copy()
    X_test = test_df[available].copy()
    y_train = train_df[target_col].astype(int)
    y_test = test_df[target_col].astype(int)

    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=available, index=X_train.index)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=available, index=X_test.index)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler, available


def preprocess_for_timeseries(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "CO2",
    lookback: int = 60,
    forecast_horizon: int = 15,
) -> tuple:
    """
    Preprocess data for CO2 time series forecasting (Model 2 - LSTM).

    Creates sequences: X[t-lookback:t] -> y[t+forecast_horizon]
    Forecast horizon 15 = predict CO2 15 minutes ahead.

    Returns:
        X_train, X_test, y_train, y_test, scaler
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
        df = _normalize_columns(df)
        df = df.copy()
        date_col = "date"
        if date_col not in df.columns:
            date_col = df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        return df

    train_df = _prepare_df(train_df)
    test_df = _prepare_df(test_df)

    feature_cols = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
    feature_cols = [c for c in feature_cols if c in train_df.columns]

    train_vals = train_df[feature_cols].values
    test_vals = test_df[feature_cols].values

    imputer = SimpleImputer(strategy="median")
    train_vals = imputer.fit_transform(train_vals)
    test_vals = imputer.transform(test_vals)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_vals)
    test_scaled = scaler.transform(test_vals)

    def create_sequences(data: np.ndarray, target_idx: int, lookback: int, horizon: int):
        X, y = [], []
        for i in range(lookback, len(data) - horizon):
            X.append(data[i - lookback : i])
            y.append(data[i + horizon - 1, target_idx])
        return np.array(X), np.array(y)

    target_idx = feature_cols.index(target_col)

    X_train, y_train = create_sequences(train_scaled, target_idx, lookback, forecast_horizon)
    X_test, y_test = create_sequences(test_scaled, target_idx, lookback, forecast_horizon)

    # Inverse scale target for evaluation (actual CO2 values)
    co2_scaler = StandardScaler()
    co2_scaler.fit(train_df[[target_col]].values)
    y_train_actual = co2_scaler.inverse_transform(y_train.reshape(-1, 1)).ravel()
    y_test_actual = co2_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

    return X_train, X_test, y_train, y_test, scaler, co2_scaler, y_train_actual, y_test_actual


def get_raw_merged_data(data_dir: Path = None) -> pd.DataFrame:
    """Load and merge all dataset files for EDA."""
    train_df, test_df, test2_df = load_occupancy_data(data_dir)
    train_df = _normalize_columns(train_df)
    test_df = _normalize_columns(test_df)
    test2_df = _normalize_columns(test2_df)
    train_df["split"] = "train"
    test_df["split"] = "test"
    test2_df["split"] = "test2"
    combined = pd.concat([train_df, test_df, test2_df], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce")
    combined = combined.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return combined
