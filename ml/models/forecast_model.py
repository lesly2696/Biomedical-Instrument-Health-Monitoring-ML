import pandas as pd
from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

MODEL_PATH = Path(__file__).resolve().parents[1] / "saved_models" / "arimax_forecaster.pkl"


def run_arimax_forecast(df_new: pd.DataFrame) -> pd.DataFrame:
    res = SARIMAXResults.load(str(MODEL_PATH))
    df = df_new.copy()

    df['days_scaled'] = df['days_since_last_cal'] / 100.0
    df['drift_accel'] = (df['days_since_last_cal'] * df['calibration_count']) / 100.0
    exog_cols = ['calibration_performed', 'days_scaled', 'drift_accel']

    # Anchor fallback to the last valid endog value in the saved ARIMAX model (never 0.0)
    last_valid_y = float(res.data.endog[-1])
    y_clean = df['mean_AC'].where(df['iso_anomaly'] == 0).interpolate().bfill().ffill().fillna(last_valid_y)

    preds = []
    next_idx = res.nobs

    for i in range(len(df)):
        next_exog = df[exog_cols].iloc[i:i+1].copy()
        next_exog.index = [next_idx]

        next_y = y_clean.iloc[i:i+1].copy()
        next_y.index = [next_idx]

        pred_val = float(res.forecast(steps=1, exog=next_exog).iloc[0])

        # Prevent negative or sudden single-step downward cliffs caused by anomaly/exog jumps
        anchor_y = float(next_y.iloc[0])
        if pred_val < max(0.0, anchor_y - 2.5):
            pred_val = anchor_y

        preds.append(round(pred_val, 3))
        res = res.append(next_y, exog=next_exog, refit=False)
        next_idx += 1

    res.save(str(MODEL_PATH))

    forecast_series = pd.Series(preds, index=df.index)
    return pd.DataFrame({
        'forecast_next_mean_ac': forecast_series,
        'forecast_drift_delta_db': (forecast_series - df['mean_AC']).round(3)
    }, index=df.index)