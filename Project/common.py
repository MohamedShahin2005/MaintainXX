"""Settings and helpers shared by the training script and the Streamlit app."""
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "industrial_calorimetric_predictive_maintenance_dataset.csv"
METRICS_PATH = BASE_DIR / "metrics.json"
METADATA_PATH = BASE_DIR / "metadata.json"

# The 22 sensor readings every model uses as input.
FEATURE_COLUMNS = [
    "ambient_temperature_c", "ambient_humidity_pct", "dsc_heat_flow_mw",
    "sample_temperature_c", "reference_temperature_c", "thermal_gradient_c",
    "heating_rate_c_min", "cooling_rate_c_min", "infrared_mean_temp_c",
    "infrared_max_temp_c", "thermal_hotspot_area_pct",
    "phase_transition_onset_c", "phase_transition_peak_c",
    "transition_enthalpy_j_g", "heat_dissipation_rate_w", "sensor_voltage_v",
    "sensor_current_ma", "vibration_level_mm_s", "mqtt_latency_ms",
    "packet_loss_pct", "edge_cpu_usage_pct", "rolling_noise_index",
]

# What the models predict.
TARGET_COLUMNS = [
    "maintenance_required", "fault_state", "anomaly_score",
    "remaining_useful_life_h",
]

# Where each trained model is saved (next to this file).
MODEL_FILES = {
    "maintenance": "maintenance_model.pkl",
    "anomaly": "anomaly_model.pkl",
    "fault_state": "fault_state_model.pkl",
    "rul": "remaining_useful_life_h.pkl",
}


def cleaning(df):
    """Drop duplicate rows and fill missing values (median / most common value)."""
    df = df.drop_duplicates().copy()
    for col in df.columns:
        if not df[col].isnull().any():
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df
