import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "saved_models" / "health_ridge_model.joblib"
_bundle = joblib.load(MODEL_PATH)
_scaler = _bundle["scaler"]
_ridge = _bundle["ridge"]

HEALTH_FEATURES = ['calibration_count', 'days_since_last_cal', 'ac_drift_rate_per_30d', 'mean_AC']


def to_health(d: float) -> str:
    if d >= 200:
        return 'Healthy'
    elif d >= 100:
        return 'Moderate_Wear'
    elif d >= 45:
        return 'Accelerated_Drift'
    return 'End_of_Life'


def run_health_prediction(df_new: pd.DataFrame) -> pd.DataFrame:
    X = df_new[HEALTH_FEATURES].fillna(0)
    X_scaled = _scaler.transform(X)
    pred_days = np.exp(_ridge.predict(X_scaled)).round(1)
    health_labels = pd.Series(pred_days, index=df_new.index).apply(to_health)

    return pd.DataFrame({
        'pred_cycle_duration_days': pred_days,
        'pred_instrument_health': health_labels
    }, index=df_new.index)