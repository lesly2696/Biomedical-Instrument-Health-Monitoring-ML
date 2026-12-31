from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from app.db import engine

SAVE_DIR = Path(__file__).resolve().parent / "saved_models"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

AC_COLS = [
    'ac_rt_250hz_db', 'ac_rt_500hz_db', 'ac_rt_1khz_db', 'ac_rt_2khz_db', 'ac_rt_4khz_db', 'ac_rt_8khz_db',
    'ac_lt_250hz_db', 'ac_lt_500hz_db', 'ac_lt_1khz_db', 'ac_lt_2khz_db', 'ac_lt_4khz_db', 'ac_lt_8khz_db'
]


def train_all():
    df = pd.read_sql("SELECT * FROM processed_features ORDER BY check_date ASC, feature_id ASC", engine)
    df['check_date'] = pd.to_datetime(df['check_date'])

    # 1. Isolation Forest (Anomaly Detection)
    df_ac = df[AC_COLS].ffill().fillna(0)
    ac_resid = df_ac - df_ac.rolling(10, min_periods=1).median().shift(1).fillna(0)

    iso_X = pd.DataFrame({
        'max_pos_jump': ac_resid.max(axis=1),
        'max_neg_jump': ac_resid.min(axis=1),
        'mean_resid': ac_resid.mean(axis=1),
    })
    iso = IsolationForest(contamination=0.028, random_state=42)
    iso.fit(iso_X)
    joblib.dump(iso, SAVE_DIR / "iso_anomaly_model.joblib")

    iso_raw = (iso.predict(iso_X) == -1)
    df['iso_anomaly'] = ((iso_raw | (df['ac_working'] == 0)) & (df['calibration_performed'] == 0)).astype(int)
    print("Saved iso_anomaly_model.joblib")

    # 2. SARIMAX(1,1,1) (Short-Term Forecaster)
    df['days_scaled'] = df['days_since_last_cal'] / 100.0
    df['drift_accel'] = (df['days_since_last_cal'] * df['calibration_count']) / 100.0
    exog_cols = ['calibration_performed', 'days_scaled', 'drift_accel']

    y_clean = df['mean_AC'].where(df['iso_anomaly'] == 0).interpolate().bfill().ffill().fillna(0.0)
    res = SARIMAX(
        y_clean,
        exog=df[exog_cols],####where my exogenous variable i used here is calibiration performed or not which used as counter 
        order=(1, 1, 1),
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False, maxiter=200)
    res.save(str(SAVE_DIR / "arimax_forecaster.pkl"))
    print("Saved arimax_forecaster.pkl")

    # 3. Log-Linear Ridge (Cycle Duration & Health)
    cal_dates = df.loc[df['calibration_performed'] == 1, 'check_date']
    raw_intervals = cal_dates.diff().dt.days.fillna((cal_dates.iloc[0] - df['check_date'].iloc[0]).days)
    intervals = raw_intervals[raw_intervals >= 14].values.astype(float)
    cal_nums = np.arange(1, len(intervals) + 1, dtype=float)

    b, log_a = np.polyfit(cal_nums, np.log(intervals), 1)        #polynominal Regression where i used as my data has beeen having bends in the straight line 
    a = np.exp(log_a)                                 # converting my log days back into normal days 
    df['cycle_duration_days'] = (a * np.exp(b * df['calibration_count'].clip(lower=1))).round(1)

    features = ['calibration_count', 'days_since_last_cal', 'ac_drift_rate_per_30d', 'mean_AC']
    X = df[features].fillna(0)
    y_days = df['cycle_duration_days']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ridge = Ridge(alpha=1.0).fit(X_scaled, np.log(y_days))

    joblib.dump({"scaler": scaler, "ridge": ridge}, SAVE_DIR / "health_ridge_model.joblib")
    print("Saved health_ridge_model.joblib")


if __name__ == "__main__":
    train_all()