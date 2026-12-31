import pandas as pd
import numpy as np
from sqlalchemy import text
from app.db import engine

STATUS_COLS = ['ac_working', 'bc_working', 'response_switch_working', 'ff_working']

AC_RT_COLS = [
    'ac_rt_250hz_db', 'ac_rt_500hz_db', 'ac_rt_1khz_db',
    'ac_rt_2khz_db', 'ac_rt_4khz_db', 'ac_rt_8khz_db'
]
AC_LT_COLS = [
    'ac_lt_250hz_db', 'ac_lt_500hz_db', 'ac_lt_1khz_db',
    'ac_lt_2khz_db', 'ac_lt_4khz_db', 'ac_lt_8khz_db'
]
BC_COLS = ['bc_250hz_db', 'bc_500hz_db', 'bc_1khz_db', 'bc_2khz_db', 'bc_4khz_db']
FF_RT_COLS = ['ff_rt_250hz_db', 'ff_rt_500hz_db', 'ff_rt_1khz_db', 'ff_rt_2khz_db', 'ff_rt_4khz_db']
FF_LT_COLS = ['ff_lt_250hz_db', 'ff_lt_500hz_db', 'ff_lt_1khz_db', 'ff_lt_2khz_db', 'ff_lt_4khz_db']

ALL_AC_COLS = AC_RT_COLS + AC_LT_COLS
ALL_CHANNEL_COLS = ALL_AC_COLS + BC_COLS + FF_RT_COLS + FF_LT_COLS


def impute_mode_per_instrument(series):
    mode_vals = series.mode()
    fill_val = mode_vals.iloc[0] if not mode_vals.empty else 0
    return series.fillna(fill_val)


def run_etl():
    unprocessed = pd.read_sql("SELECT * FROM raw_data WHERE is_processed = FALSE", engine)
    if unprocessed.empty:
        print("No new rows in raw_data to process.")
        return

    instruments = tuple(unprocessed['instrument_id'].unique().tolist())
    inst_filter = f"('{instruments[0]}')" if len(instruments) == 1 else str(instruments)

    df = pd.read_sql(
        f"SELECT * FROM raw_data WHERE instrument_id IN {inst_filter} ORDER BY instrument_id, check_date ASC, record_id ASC",
        engine
    )
    df['check_date'] = pd.to_datetime(df['check_date'])

    # 1. Mode imputation on single channels & hardware status flags
    for col in STATUS_COLS + ALL_CHANNEL_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df.groupby('instrument_id')[col].transform(impute_mode_per_instrument)
        df[col] = df[col].round().astype(int)

    # 2. Mean AC + Mean imputation safeguard
    df['mean_AC'] = df[ALL_AC_COLS].mean(axis=1)
    df['mean_AC'] = df.groupby('instrument_id')['mean_AC'].transform(
        lambda s: s.fillna(s.mean())
    ).fillna(0.0)

    # 3. Engineered features
    df['needs_calibration'] = ((df[ALL_AC_COLS] >= 10).sum(axis=1) >= 2).astype(int)

    df['anomaly'] = (
        (df[ALL_AC_COLS] > 10).any(axis=1)
        | (df[ALL_AC_COLS] <= -10).any(axis=1)
        | (df['ac_working'] == 0)
    ).astype(int)

    df['ear_asymmetry'] = (df[AC_RT_COLS].mean(axis=1) - df[AC_LT_COLS].mean(axis=1)).abs()

    df['ac_rolling_resid'] = df.groupby('instrument_id')['mean_AC'].transform(
        lambda s: s - s.rolling(10, min_periods=1).median().shift(1).fillna(0)
    )

    prev_needs_cal = df.groupby('instrument_id')['needs_calibration'].shift(1).fillna(0)
    df['calibration_performed'] = (
        (prev_needs_cal == 1)
        & (df['mean_AC'] <= 1.5)
        & (df['anomaly'] == 0)
    ).astype(int)

    df['calibration_count'] = df.groupby('instrument_id')['calibration_performed'].cumsum()

    last_cal_date = (
        df['check_date']
        .where(df['calibration_performed'] == 1)
        .groupby(df['instrument_id'])
        .ffill()
        .fillna(df.groupby('instrument_id')['check_date'].transform('first'))
    )
    df['days_since_last_cal'] = (df['check_date'] - last_cal_date).dt.days

    df['ac_drift_rate_per_30d'] = (
        df['mean_AC'] / df['days_since_last_cal'].clip(lower=1)
    ) * 30

    # 4. Save newly processed rows to processed_features
    new_rows = df[df['is_processed'] == False].copy()
    new_rows['check_date'] = new_rows['check_date'].dt.date
    cols_to_drop = ['created_at', 'is_processed']
    new_rows = new_rows.drop(columns=[c for c in cols_to_drop if c in new_rows.columns])

    new_rows.to_sql('processed_features', engine, if_exists='append', index=False)

    rec_ids = tuple(new_rows['record_id'].tolist())
    id_list = f"({rec_ids[0]})" if len(rec_ids) == 1 else str(rec_ids)
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE raw_data SET is_processed = TRUE WHERE record_id IN {id_list}"))

    print(f"ETL complete: {len(new_rows)} rows written to processed_features.")


if __name__ == "__main__":
    run_etl()