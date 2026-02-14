#!/usr/bin/env python3
"""
Standalone execution: EDA + Model 1 + Model 2 without Jupyter.
Use this when jupyter nbconvert has environment restrictions.

Usage: conda activate usd-aai && python scripts/run_models.py
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

output_dir = PROJECT_ROOT / "outputs"
output_dir.mkdir(exist_ok=True)


def run_eda():
    """Execute EDA steps: load, plot, export."""
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    from src.preprocessing import get_raw_merged_data

    print("\n[1/3] Running EDA...")
    df = get_raw_merged_data()
    df["hour"] = df["date"].dt.hour
    df["date_only"] = df["date"].dt.date

    # CO2 vs Occupancy
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    df.boxplot(column="CO2", by="Occupancy", ax=ax[0])
    ax[0].set_title("CO2 by Occupancy Status")
    ax[0].set_xlabel("Occupancy (0=Empty, 1=Occupied)")
    sns.violinplot(data=df, x="Occupancy", y="CO2", ax=ax[1])
    ax[1].set_title("CO2 Distribution by Occupancy")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(output_dir / "co2_vs_occupancy.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Light vs Occupancy
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    df.boxplot(column="Light", by="Occupancy", ax=ax[0])
    ax[0].set_title("Light (Lux) by Occupancy Status")
    sns.violinplot(data=df, x="Occupancy", y="Light", ax=ax[1])
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(output_dir / "light_vs_occupancy.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Time-of-day
    hourly = df.groupby("hour").agg({"Occupancy": "mean", "CO2": "mean", "Light": "mean"}).reset_index()
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    axes[0].bar(hourly["hour"], hourly["Occupancy"], color="steelblue")
    axes[0].set_title("Average Occupancy Rate by Hour of Day")
    axes[1].plot(hourly["hour"], hourly["CO2"], "b-o", markersize=4)
    axes[1].set_title("Average CO2 by Hour of Day")
    axes[2].plot(hourly["hour"], hourly["Light"], "g-o", markersize=4)
    axes[2].set_title("Average Light by Hour of Day")
    plt.tight_layout()
    plt.savefig(output_dir / "time_of_day_patterns.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    corr = df[["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    df.to_csv(output_dir / "eda_processed_data.csv", index=False)
    print("  -> EDA complete. Outputs saved.")


def run_model1():
    """Train and evaluate occupancy classifier."""
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

    from src.preprocessing import load_occupancy_data, preprocess_for_classification
    from src.models import build_occupancy_classifier, train_occupancy_model

    print("\n[2/3] Running Model 1 (Occupancy Classifier)...")
    train_df, test_df, _ = load_occupancy_data()
    feature_cols = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "hour", "rolling_co2_3", "rolling_light_3"]
    X_train, X_test, y_train, y_test, scaler, _ = preprocess_for_classification(train_df, test_df, feature_cols=feature_cols)

    model = build_occupancy_classifier(input_dim=X_train.shape[1])
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    train_occupancy_model(model, X_tr, y_tr, X_val, y_val, epochs=50, batch_size=32, verbose=0)

    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int).ravel()
    print(classification_report(y_test, y_pred, target_names=["Empty", "Occupied"]))
    cm = confusion_matrix(y_test, y_pred)

    # Save plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0], xticklabels=["Empty", "Occupied"], yticklabels=["Empty", "Occupied"])
    axes[0].set_title("Confusion Matrix")
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    axes[1].plot(fpr, tpr, "b-", label=f"AUC={auc(fpr, tpr):.3f}")
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_title("ROC Curve")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(output_dir / "model1_confusion_roc.png", dpi=150, bbox_inches="tight")
    plt.close()

    pd.DataFrame({"actual": y_test, "predicted": y_pred, "predicted_probability": y_pred_proba.ravel()}).to_csv(output_dir / "model1_occupancy_predictions.csv", index=False)
    model.save(output_dir / "model1_occupancy_classifier.keras")
    print("  -> Model 1 complete. Saved model and predictions.")


def run_model2():
    """Train and evaluate CO2 LSTM."""
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    from src.preprocessing import load_occupancy_data, preprocess_for_timeseries
    from src.models import build_co2_lstm, train_lstm_model

    print("\n[3/3] Running Model 2 (CO2 LSTM)...")
    train_df, test_df, _ = load_occupancy_data()
    X_train, X_test, y_train, y_test, _, co2_scaler, _, y_test_actual = preprocess_for_timeseries(train_df, test_df, lookback=60, forecast_horizon=15)

    model = build_co2_lstm(lookback=X_train.shape[1], n_features=X_train.shape[2])
    n_val = int(0.2 * len(X_train))
    train_lstm_model(model, X_train[:-n_val], y_train[:-n_val], X_train[-n_val:], y_train[-n_val:], epochs=50, batch_size=32, verbose=0)

    y_pred_scaled = model.predict(X_test)
    y_pred_actual = co2_scaler.inverse_transform(y_pred_scaled).ravel()
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    print(f"  RMSE: {rmse:.2f} ppm, MAE: {mae:.2f} ppm")

    fig, ax = plt.subplots(figsize=(14, 5))
    n_show = min(500, len(y_test_actual))
    ax.plot(y_test_actual[:n_show], "b-", label="Actual CO2", alpha=0.8)
    ax.plot(y_pred_actual[:n_show], "r--", label="Predicted CO2", alpha=0.8)
    ax.set_title("Actual vs Predicted CO2 (15 min ahead)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "model2_actual_vs_predicted_co2.png", dpi=150, bbox_inches="tight")
    plt.close()

    pd.DataFrame({"actual_co2": y_test_actual, "predicted_co2": y_pred_actual}).to_csv(output_dir / "model2_co2_predictions.csv", index=False)
    model.save(output_dir / "model2_lstm_co2.keras")
    print("  -> Model 2 complete. Saved model and predictions.")


def main():
    print("=" * 60)
    print("Smart Building Occupancy Detection - Full Pipeline")
    print("=" * 60)
    run_eda()
    run_model1()
    run_model2()
    print("\n" + "=" * 60)
    print("All steps complete. Outputs in outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
