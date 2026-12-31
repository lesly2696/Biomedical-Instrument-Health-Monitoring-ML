from datetime import date
import pandas as pd
from flask import Blueprint, flash, redirect, render_template, request, url_for
from sqlalchemy import text

from app.db import engine
from pipeline.clean_and_engineer import run_etl
from ml.inference_hub import run_all_models

main_bp = Blueprint("main", __name__)

AC_RT_COLS = ["AC_Rt_250", "AC_Rt_500", "AC_Rt_1000", "AC_Rt_2000", "AC_Rt_4000", "AC_Rt_8000"]
AC_LT_COLS = ["AC_Lt_250", "AC_Lt_500", "AC_Lt_1000", "AC_Lt_2000", "AC_Lt_4000", "AC_Lt_8000"]
BC_COLS = ["BC_250", "BC_500", "BC_1000", "BC_2000", "BC_4000"]
FF_RT_COLS = ["FF_Rt_250", "FF_Rt_500", "FF_Rt_1000", "FF_Rt_2000", "FF_Rt_4000"]
FF_LT_COLS = ["FF_Lt_250", "FF_Lt_500", "FF_Lt_1000", "FF_Lt_2000", "FF_Lt_4000"]

STATUS_COLS = ["ac_working", "bc_working", "response_switch_working", "ff_working"]
ALL_NUMERIC_COLS = AC_RT_COLS + AC_LT_COLS + BC_COLS + FF_RT_COLS + FF_LT_COLS


def _parse_optional_float(val):
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _build_clinician_alert(row: dict) -> dict:
    """
    Translates ML & ETL outputs into a clear clinician-facing action alert:
      1. Anomaly / hardware fault -> Red alert ('Check the instrument connection')
      2. Calibration due / drift threshold exceeded -> Amber alert ('Calibration needed')
      3. Normal within-tolerance check -> Green alert ('Everything is fine')
    """
    inst_id = row.get("instrument_id", "Instrument")
    mean_ac = float(row.get("mean_AC", 0.0))
    next_ac = float(row.get("forecast_next_mean_ac", mean_ac))
    health = str(row.get("pred_instrument_health", "Healthy"))
    cycle_days = int(row.get("pred_cycle_duration_days", 180))
    anomaly_score = row.get("anomaly_score", 0.0)

    hw_fault = any(
        int(row.get(col, 1)) == 0
        for col in ["ac_working", "bc_working", "response_switch_working", "ff_working"]
    )
    is_anomaly = int(row.get("iso_anomaly", 0)) == 1 or int(row.get("rule_anomaly", 0)) == 1

    if hw_fault or is_anomaly:
        return {
            "category": "danger",
            "title": "Check the instrument connection",
            "detail": (
                f"[{inst_id}] Anomalous reading or hardware fault detected "
                f"(Mean AC: {mean_ac:.2f} dB, Anomaly Score: {anomaly_score}). "
                "Verify headphone/bone vibrator leads, patient response switch, and power connections, then re-test."
            ),
        }

    needs_cal = (
        int(row.get("needs_calibration", 0)) == 1
        or next_ac >= 5.0
        or health in ("End_of_Life", "Accelerated_Drift")
    )
    if needs_cal:
        return {
            "category": "warning",
            "title": "Calibration needed",
            "detail": (
                f"[{inst_id}] Calibration drift threshold reached "
                f"(Current Mean AC: {mean_ac:.2f} dB, Next Forecast: {next_ac:.2f} dB, "
                f"Status: {health}, Est. Cycle: {cycle_days} days). Notify Biomedical Engineering."
            ),
        }

    return {
        "category": "success",
        "title": "Everything is fine",
        "detail": (
            f"[{inst_id}] Daily QC check passed within normal tolerance "
            f"(Mean AC: {mean_ac:.2f} dB, Next Forecast: {next_ac:.2f} dB, Health: {health})."
        ),
    }


@main_bp.route("/", methods=["GET"])
def index():
    return render_template(
        "input_form.html",
        today=date.today().isoformat(),
        ac_rt_cols=AC_RT_COLS,
        ac_lt_cols=AC_LT_COLS,
        bc_cols=BC_COLS,
        ff_rt_cols=FF_RT_COLS,
        ff_lt_cols=FF_LT_COLS,
    )


@main_bp.route("/submit_form", methods=["POST"])
def submit_form():
    try:
        row = {
            "check_date": request.form.get("check_date") or date.today().isoformat(),
            "instrument_id": request.form.get("instrument_id", "Piano01").strip(),
            "clinician_id": request.form.get("clinician_id", "CLN_01").strip(),
        }
        for col in STATUS_COLS:
            row[col] = int(request.form.get(col, 1))
        for col in ALL_NUMERIC_COLS:
            row[col] = _parse_optional_float(request.form.get(col))

        df_new = pd.DataFrame([row])
        df_new["check_date"] = pd.to_datetime(df_new["check_date"]).dt.date
        df_new.to_sql("raw_data", engine, if_exists="append", index=False)

        run_etl()
        run_all_models()

        latest_df = pd.read_sql(
            """
            SELECT *
            FROM engineer_dashboard_metrics
            WHERE instrument_id = %(inst)s
            ORDER BY metric_id DESC
            LIMIT 1
            """,
            engine,
            params={"inst": row["instrument_id"]},
        )

        if not latest_df.empty:
            alert = _build_clinician_alert(latest_df.iloc[0].to_dict())
            flash(f"{alert['title']} — {alert['detail']}", alert["category"])
        else:
            flash("Everything is fine — Daily QC record saved.", "success")

    except Exception as exc:
        flash(f"Error processing QC check: {exc}", "danger")

    return redirect(url_for("main.index"))


@main_bp.route("/upload_csv", methods=["POST"])
def upload_csv():
    file = request.files.get("csv_file")
    if not file or file.filename == "":
        flash("Please select a valid CSV file before uploading.", "warning")
        return redirect(url_for("main.index"))

    try:
        df_csv = pd.read_csv(file)
        required_cols = ["check_date", "instrument_id", "clinician_id"] + STATUS_COLS + ALL_NUMERIC_COLS
        missing = [c for c in required_cols if c not in df_csv.columns]
        if missing:
            flash(f"CSV is missing required columns: {', '.join(missing)}", "danger")
            return redirect(url_for("main.index"))

        df_clean = df_csv[required_cols].copy()
        df_clean["check_date"] = pd.to_datetime(df_clean["check_date"]).dt.date
        for col in STATUS_COLS:
            df_clean[col] = df_clean[col].fillna(1).astype(int)
        for col in ALL_NUMERIC_COLS:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

        df_clean.to_sql("raw_data", engine, if_exists="append", index=False)

        run_etl()
        run_all_models()

        latest_df = pd.read_sql(
            "SELECT * FROM engineer_dashboard_metrics ORDER BY metric_id DESC LIMIT 1",
            engine,
        )
        if not latest_df.empty:
            alert = _build_clinician_alert(latest_df.iloc[0].to_dict())
            flash(
                f"Uploaded {len(df_clean)} rows. Latest check: {alert['title']} — {alert['detail']}",
                alert["category"],
            )
        else:
            flash(f"Successfully uploaded and scored {len(df_clean)} QC records.", "success")

    except Exception as exc:
        flash(f"CSV upload failed: {exc}", "danger")

    return redirect(url_for("main.index"))


@main_bp.route("/dashboard", methods=["GET"])
def engineer_dashboard():
    selected_inst = request.args.get("instrument_id", "ALL")

    instruments_df = pd.read_sql(
        "SELECT DISTINCT instrument_id FROM engineer_dashboard_metrics ORDER BY instrument_id",
        engine,
    )
    instruments = instruments_df["instrument_id"].tolist()

    query = "SELECT * FROM engineer_dashboard_metrics"
    params = {}
    if selected_inst != "ALL":
        query += " WHERE instrument_id = %(inst)s"
        params["inst"] = selected_inst
    query += " ORDER BY check_date DESC, metric_id DESC LIMIT 200"

    df = pd.read_sql(query, engine, params=params)

    # Fetch matching raw_data rows so the Edit modal can pre-populate exact sensor values
    raw_map = {}
    if not df.empty:
        rids = tuple(int(x) for x in df["record_id"].tolist())
        rid_filter = f"({rids[0]})" if len(rids) == 1 else str(rids)
        raw_df = pd.read_sql(f"SELECT * FROM raw_data WHERE record_id IN {rid_filter}", engine)
        if not raw_df.empty:
            raw_df["check_date"] = raw_df["check_date"].astype(str)
            raw_map = {int(row["record_id"]): row.to_dict() for _, row in raw_df.iterrows()}

    latest = df.iloc[0].to_dict() if not df.empty else None
    critical_count = int((df["maintenance_priority"] == "Critical").sum()) if not df.empty else 0
    high_count = int((df["maintenance_priority"] == "High").sum()) if not df.empty else 0
    anomaly_count = int((df["iso_anomaly"] == 1).sum()) if not df.empty else 0

    chart_df = df.head(30).iloc[::-1]
    chart_labels = [str(d) for d in chart_df["check_date"].tolist()] if not chart_df.empty else []
    chart_mean_ac = chart_df["mean_AC"].round(2).tolist() if not chart_df.empty else []
    chart_forecast_ac = chart_df["forecast_next_mean_ac"].round(2).tolist() if not chart_df.empty else []

    return render_template(
        "engineer_ui.html",
        records=df.to_dict(orient="records"),
        raw_map=raw_map,
        latest=latest,
        instruments=instruments,
        selected_inst=selected_inst,
        critical_count=critical_count,
        high_count=high_count,
        anomaly_count=anomaly_count,
        chart_labels=chart_labels,
        chart_mean_ac=chart_mean_ac,
        chart_forecast_ac=chart_forecast_ac,
        today=date.today().isoformat(),
        ac_rt_cols=AC_RT_COLS,
        ac_lt_cols=AC_LT_COLS,
        bc_cols=BC_COLS,
        ff_rt_cols=FF_RT_COLS,
        ff_lt_cols=FF_LT_COLS,
    )


@main_bp.route("/add_record", methods=["POST"])
def add_record():
    selected_inst = request.form.get("selected_inst", "ALL")
    try:
        row = {
            "check_date": request.form.get("check_date") or date.today().isoformat(),
            "instrument_id": request.form.get("instrument_id", "Piano01").strip(),
            "clinician_id": request.form.get("clinician_id", "ENG_ADMIN").strip(),
        }
        for col in STATUS_COLS:
            row[col] = int(request.form.get(col, 1))
        for col in ALL_NUMERIC_COLS:
            row[col] = _parse_optional_float(request.form.get(col))

        df_new = pd.DataFrame([row])
        df_new["check_date"] = pd.to_datetime(df_new["check_date"]).dt.date
        df_new.to_sql("raw_data", engine, if_exists="append", index=False)

        run_etl()
        run_all_models()
        flash("New QC record added and scored by the ML pipeline.", "success")
    except Exception as exc:
        flash(f"Failed to add record: {exc}", "danger")

    return redirect(url_for("main.engineer_dashboard", instrument_id=selected_inst))


@main_bp.route("/edit_record/<int:record_id>", methods=["POST"])
def edit_record(record_id: int):
    selected_inst = request.form.get("selected_inst", "ALL")
    try:
        updates = {
            "record_id": record_id,
            "check_date": request.form.get("check_date") or date.today().isoformat(),
            "instrument_id": request.form.get("instrument_id", "Piano01").strip(),
            "clinician_id": request.form.get("clinician_id", "ENG_ADMIN").strip(),
        }
        for col in STATUS_COLS:
            updates[col] = int(request.form.get(col, 1))
        for col in ALL_NUMERIC_COLS:
            updates[col] = _parse_optional_float(request.form.get(col))

        set_clauses = ", ".join(f"{col} = :{col}" for col in updates if col != "record_id")

        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM engineer_dashboard_metrics WHERE record_id = :record_id"),
                {"record_id": record_id},
            )
            conn.execute(
                text("DELETE FROM powerbi_analytics WHERE record_id = :record_id"),
                {"record_id": record_id},
            )
            conn.execute(
                text("DELETE FROM processed_features WHERE record_id = :record_id"),
                {"record_id": record_id},
            )
            conn.execute(
                text(f"UPDATE raw_data SET {set_clauses}, is_processed = FALSE WHERE record_id = :record_id"),
                updates,
            )

        run_etl()
        run_all_models()
        flash(f"Record #{record_id} updated and re-scored successfully.", "success")
    except Exception as exc:
        flash(f"Failed to update record #{record_id}: {exc}", "danger")

    return redirect(url_for("main.engineer_dashboard", instrument_id=selected_inst))


@main_bp.route("/delete_record/<int:record_id>", methods=["POST"])
def delete_record(record_id: int):
    selected_inst = request.form.get("selected_inst", "ALL")
    try:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM engineer_dashboard_metrics WHERE record_id = :rid"),
                {"rid": record_id},
            )
            conn.execute(
                text("DELETE FROM powerbi_analytics WHERE record_id = :rid"),
                {"rid": record_id},
            )
            conn.execute(
                text("DELETE FROM processed_features WHERE record_id = :rid"),
                {"rid": record_id},
            )
            conn.execute(
                text("DELETE FROM raw_data WHERE record_id = :rid"),
                {"rid": record_id},
            )
        flash(f"Record #{record_id} deleted from all database tables.", "success")
    except Exception as exc:
        flash(f"Failed to delete record #{record_id}: {exc}", "danger")

    return redirect(url_for("main.engineer_dashboard", instrument_id=selected_inst))