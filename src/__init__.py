"""
Smart Building Occupancy Detection & Forecasting - Source Package
AAI-530 Final Project
"""

from .preprocessing import (
    load_occupancy_data,
    preprocess_for_classification,
    preprocess_for_timeseries,
    get_raw_merged_data,
)

__all__ = [
    "load_occupancy_data",
    "preprocess_for_classification",
    "preprocess_for_timeseries",
    "get_raw_merged_data",
]

# Models require tensorflow - import separately when needed:
# from src.models import build_occupancy_classifier, build_co2_lstm
