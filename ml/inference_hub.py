import pandas as pd
from sqlalchemy import text
from app.db import engine
from ml.models.anomaly_model import run_anomaly_detection
from ml.models.forecast_model import run_arimax_forecast
from ml.models.health_model import run_health_prediction


def run_all_models():
    unpredicted = pd.read_sql("SELECT * FROM processed_features WHERE is_predicted = FALSE", engine)
    if unpredicted.empty:
        print("No new rows in processed_features to score.")
        return

    instruments = tuple(unpredicted['instrument_id'].unique().tolist())
    inst_filter = f"('{instruments[0]}')" if len(instruments) == 1 else str(instruments)
    df_hist = pd.read_sql(
        f"SELECT * FROM processed_features WHERE instrument_id IN {inst_filter} ORDER BY instrument_id, check_date ASC, feature_id ASC",
        engine
    )

    # 1. Anomaly Detection (needs full history for rolling baseline)
    anom_all = run_anomaly_detection(df_hist)
    df_hist = pd.concat([df_hist, anom_all], axis=1)

    df_new = df_hist[df_hist['is_predicted'] == False].copy()

    # 2. ARIMAX Forecast & 3. Health Prediction
    fcst_out = run_arimax_forecast(df_new)
    health_out = run_health_prediction(df_new)

    results = pd.concat([df_new, fcst_out, health_out], axis=1)

    def triage(row):
        if row['iso_anomaly'] == 1:
            return 'Critical', 'Inspect transducer / switch immediately (Spike or hardware fault)'
        elif row['pred_instrument_health'] in ['End_of_Life', 'Accelerated_Drift']:
            return 'High', f"Cycle life at {row['pred_cycle_duration_days']} days ({row['pred_instrument_health']})"
        elif row['needs_calibration'] == 1 or row['forecast_next_mean_ac'] >= 5.0:
            return 'Medium', f"Schedule calibration (Forecast next AC: {row['forecast_next_mean_ac']} dB)"
        return 'Low', 'Operating within normal biological calibration limits'

    results[['maintenance_priority', 'diagnostic_note']] = results.apply(triage, axis=1, result_type='expand')

    # Write to Power BI Table
    pbi_cols = [
        'record_id', 'check_date', 'instrument_id', 'clinician_id',
        'mean_AC', 'ear_asymmetry', 'days_since_last_cal', 'calibration_count', 'ac_drift_rate_per_30d',
        'iso_anomaly', 'anomaly_score',
        'forecast_next_mean_ac', 'forecast_drift_delta_db',
        'pred_cycle_duration_days', 'pred_instrument_health'
    ]
    results[pbi_cols].to_sql('powerbi_analytics', engine, if_exists='append', index=False)

    # Write to Engineer UI Table
    eng_cols = [
        'record_id', 'check_date', 'instrument_id',
        'ac_working', 'bc_working', 'response_switch_working', 'ff_working',
        'mean_AC', 'ear_asymmetry', 'ac_rolling_resid',
        'iso_anomaly', 'anomaly_score',
        'forecast_next_mean_ac', 'forecast_drift_delta_db',
        'pred_cycle_duration_days', 'pred_instrument_health',
        'maintenance_priority', 'diagnostic_note'
    ]
    results[eng_cols].to_sql('engineer_dashboard_metrics', engine, if_exists='append', index=False)

    feat_ids = tuple(df_new['feature_id'].tolist())
    id_list = f"({feat_ids[0]})" if len(feat_ids) == 1 else str(feat_ids)
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE processed_features SET is_predicted = TRUE WHERE feature_id IN {id_list}"))

    print(f"Inference complete: {len(results)} rows written to powerbi_analytics & engineer_dashboard_metrics.")


if __name__ == "__main__":
    run_all_models()