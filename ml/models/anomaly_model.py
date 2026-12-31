import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "saved_models" / "iso_anomaly_model.joblib"
_iso_model = joblib.load(MODEL_PATH)

AC_COLS = [
    'ac_rt_250hz_db', 'ac_rt_500hz_db', 'ac_rt_1khz_db', 'ac_rt_2khz_db', 'ac_rt_4khz_db', 'ac_rt_8khz_db',
    'ac_lt_250hz_db', 'ac_lt_500hz_db', 'ac_lt_1khz_db', 'ac_lt_2khz_db', 'ac_lt_4khz_db', 'ac_lt_8khz_db'
]


def run_anomaly_detection(df_full_history: pd.DataFrame) -> pd.DataFrame:
    df = df_full_history.copy()
    df_ac = df[AC_COLS].ffill().fillna(0)
    ac_resid = df_ac - df_ac.rolling(10, min_periods=1).median().shift(1).fillna(0)

    iso_X = pd.DataFrame({
        'max_pos_jump': ac_resid.max(axis=1),
        'max_neg_jump': ac_resid.min(axis=1),
        'mean_resid': ac_resid.mean(axis=1),
    }, index=df.index)

    iso_raw = (_iso_model.predict(iso_X) == -1)
    anomaly_score = (-_iso_model.decision_function(iso_X)).round(4)
    iso_anomaly = ((iso_raw | (df['ac_working'] == 0)) & (df['calibration_performed'] == 0)).astype(int)

    return pd.DataFrame({
        'iso_anomaly': iso_anomaly,
        'anomaly_score': anomaly_score
    }, index=df.index)