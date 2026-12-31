# Biomedical Instrument Health Monitoring & Predictive Analytics

## Project Overview

An AI/ML-powered biomedical instrument health monitoring system designed to monitor audiology equipment performance, identify abnormal calibration patterns, forecast instrument trends, and support predictive maintenance decisions.

The application integrates machine learning, data preprocessing, SQL database management, and an interactive Flask dashboard.

## Problem Statement

Biomedical audiology instruments require regular calibration and performance monitoring to maintain measurement reliability.

Traditional monitoring often relies on periodic manual checks, making it difficult to identify gradual deterioration, sudden deviations, and potential equipment failures early.

This project aims to introduce data-driven predictive monitoring to support proactive equipment maintenance.

## Project Objectives

- Monitor instrument calibration and performance trends.
- Identify abnormal changes and sudden spikes.
- Forecast future instrument performance.
- Estimate instrument health and lifecycle indicators.
- Generate priority alerts to support maintenance decisions.

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Backend | Flask |
| Database | SQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Time-Series Forecasting | SARIMAX |
| Anomaly Detection | Isolation Forest |
| Predictive Modelling | Ridge Regression |
| Dashboard | HTML, CSS, JavaScript |

## System Architecture


## System Architecture

```mermaid
flowchart TD
    A[ Audiometer Calibration CSV ] --> B[ Data Cleaning and Feature Engineering ]

    B --> C[(SQL Database)]

    C --> D[Machine Learning Layer]

    D --> E[SARIMAX Forecasting]
    D --> F[Isolation Forest Anomaly Detection]
    D --> G[Ridge Health Prediction]

    E --> H[Inference Hub]
    F --> H
    G --> H

    H --> I[Flask Application]
    I --> J[Instrument Health Dashboard]
    I --> K[Forecast and Spike Monitoring]
    I --> L[Priority Alerts]
```


## Machine Learning Components

- **SARIMAX:** Time-series forecasting of instrument performance.
- **Isolation Forest:** Detection of anomalous observations.
- **Ridge Regression:** Instrument health prediction.
- **Inference Hub:** Coordinates model predictions for dashboard integration.

## Dashboard Features

- Latest instrument health status.
- Actual versus forecasted mean AC values.
- Spike detection.
- Priority alerts.
- Estimated instrument lifecycle indicators.

## Project Structure

```text
ML_project/
│
├── app/
│   ├── templates/
│   ├── __init__.py
│   ├── db.py
│   └── routes.py
│
├── ml/
│   ├── models/
│   ├── saved_models/
│   ├── inference_hub.py
│   └── train_models.py
│
├── pipeline/
│   └── clean_and_engineer.py
│
├── sql/
│   └── schema.sql
│
├── audiometer_raw_proforma_Piano01.csv
├── requirements.txt
├── run.py
└── seed_csv.py
```


## Application Screenshots

### 1. Instrument Health Monitoring Dashboard
![Dashboard](docs/images/Dashboard%203.png)

### 2. Audiometer QC Data Entry
![QC Input](docs/images/Dashboard1.png)

### 3. Calibration Parameters
![Calibration Form](docs/images/Dashboard2.png)

### 4. Historical Diagnostic Logs
![Diagnostic Logs](docs/images/Dashboard4.png)


## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/lesly2696/Biomedical-Instrument-Health-Monitoring-ML.git
cd Biomedical-Instrument-Health-Monitoring-ML
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python run.py
```

Open your browser:

```text
http://127.0.0.1:5000/dashboard
```

## Future Improvements

- Integration with real-time calibration data.
- Advanced predictive maintenance models.
- Remaining useful life estimation.
- Equipment-specific calibration standards integration.
- Explainable AI for anomaly identification.
- Cloud deployment and remote monitoring.
- Automated maintenance recommendations.

## Disclaimer

This application is intended as a biomedical equipment monitoring and predictive maintenance support system. Model-generated alerts and predictions require validation against applicable calibration standards and qualified engineering assessment before operational decisions.

---

**Developed by:** Aravind Kumar R.

**Domain:** Biomedical Engineering | Artificial Intelligence | Machine Learning | Predictive Maintenance

**GitHub:** https://github.com/lesly2696/Biomedical-Instrument-Health-Monitoring-ML