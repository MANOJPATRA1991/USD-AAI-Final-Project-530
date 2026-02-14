"""
Machine learning models for Occupancy Detection & CO2 forecasting.
Model 1: Fully Connected NN for Occupancy Classification
Model 2: LSTM for CO2 Time Series Prediction
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_occupancy_classifier(
    input_dim: int = 5,
    hidden_layers: list = None,
    dropout: float = 0.2,
) -> keras.Model:
    """
    Build fully connected neural network for occupancy classification.

    Architecture:
        Input -> Dense(64, relu) -> Dense(32, relu) -> Dense(1, sigmoid)

    Args:
        input_dim: Number of input features
        hidden_layers: List of (units, activation) or None for default
        dropout: Dropout rate

    Returns:
        Compiled Keras model
    """
    if hidden_layers is None:
        hidden_layers = [(64, "relu"), (32, "relu")]

    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for units, activation in hidden_layers:
        x = layers.Dense(units, activation=activation)(x)
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(), keras.metrics.Recall()],
    )
    return model


def build_co2_lstm(
    lookback: int,
    n_features: int,
    lstm_units: int = 50,
    dropout: float = 0.2,
) -> keras.Model:
    """
    Build LSTM model for CO2 time series forecasting.

    Architecture:
        LSTM(50) -> Dropout(0.2) -> Dense(1)

    Args:
        lookback: Sequence length (timesteps)
        n_features: Number of features per timestep
        lstm_units: LSTM hidden units
        dropout: Dropout rate

    Returns:
        Compiled Keras model
    """
    inputs = keras.Input(shape=(lookback, n_features))
    x = layers.LSTM(lstm_units, return_sequences=False)(inputs)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_occupancy_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    epochs: int = 50,
    batch_size: int = 32,
    verbose: int = 1,
) -> keras.callbacks.History:
    """Train occupancy classifier with early stopping."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss" if X_val is not None else "loss",
            patience=10,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss" if X_val is not None else "loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
        ),
    ]
    validation_data = (X_val, y_val) if X_val is not None else None
    return model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )


def train_lstm_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    epochs: int = 50,
    batch_size: int = 32,
    verbose: int = 1,
) -> keras.callbacks.History:
    """Train LSTM model with early stopping."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss" if X_val is not None else "loss",
            patience=10,
            restore_best_weights=True,
        ),
    ]
    validation_data = (X_val, y_val) if X_val is not None else None
    return model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
