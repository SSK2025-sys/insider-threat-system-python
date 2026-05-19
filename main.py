from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles

import pandas as pd
import joblib
import json

from pathlib import Path

# =========================
# APP
# =========================
app = FastAPI()

# =========================
# BASE PATHS
# =========================
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"

REPORTS_DIR = BASE_DIR / "reports"

# =========================
# CREATE REPORTS DIRECTORY
# =========================
REPORTS_DIR.mkdir(exist_ok=True)

# =========================
# STATIC FILES
# =========================
app.mount(
    "/reports",
    StaticFiles(directory=REPORTS_DIR),
    name="reports"
)

# =========================
# LOAD MODEL
# =========================
model_path = (
        MODEL_DIR /
        "insider_rf_model.pkl"
)

columns_path = (
        MODEL_DIR /
        "training_columns.pkl"
)

model = joblib.load(model_path)

training_columns = joblib.load(
    columns_path
)

# =========================
# HOME ENDPOINT
# =========================
@app.get("/")
def home():

    return {
        "message":
            "Insider Threat AI Service Running"
    }

# =========================
# ANALYSE ENDPOINT
# =========================
@app.post("/api/v1/analyse")
async def analyse(
        file: UploadFile = File(...)
):

    # =========================
    # READ CSV
    # =========================
    data = pd.read_csv(file.file)

    # =========================
    # KEEP ORIGINAL COPY
    # =========================
    output = data.copy()

    # =========================
    # REMOVE TARGET COLUMN
    # =========================
    if "is_malicious" in data.columns:

        X = data.drop(
            "is_malicious",
            axis=1
        )

    else:

        X = data

    # =========================
    # ENCODE CATEGORICAL DATA
    # =========================
    X = pd.get_dummies(
        X,
        drop_first=True
    )

    # =========================
    # ALIGN TRAINING COLUMNS
    # =========================
    X = X.reindex(
        columns=training_columns,
        fill_value=0
    )

    # =========================
    # PREDICTIONS
    # =========================
    predictions = model.predict(X)

    probabilities = model.predict_proba(
        X
    )[:, 1]

    output["prediction"] = predictions

    output["confidence_score"] = (
        probabilities.round(4)
    )

    # =========================
    # RISK LEVEL ENGINE
    # =========================
    def risk_level(score):

        if score >= 0.7:
            return "HIGH RISK"

        elif score >= 0.4:
            return "MEDIUM RISK"

        return "LOW RISK"

    output["risk_level"] = output[
        "confidence_score"
    ].apply(risk_level)

    # =========================
    # EXPLANATION ENGINE
    # =========================
    def explain(row):

        reasons = []

        if row.get(
                "late_exit_flag", 0
        ) == 1:

            reasons.append(
                "Late exit behaviour detected"
            )

        if row.get(
                "entry_during_weekend", 0
        ) == 1:

            reasons.append(
                "Weekend access activity"
            )

        if row.get(
                "total_files_burned", 0
        ) > 0:

            reasons.append(
                "Suspicious file deletion activity"
            )

        if row.get(
                "num_printed_pages_off_hours", 0
        ) > 0:

            reasons.append(
                "Off-hours printing behaviour"
            )

        if len(reasons) == 0:

            return (
                "No major behavioural threats detected"
            )

        return ", ".join(reasons)

    output["explanation"] = output.apply(
        explain,
        axis=1
    )

    # =========================
    # LOAD TRAINING METRICS
    # =========================
    metrics_path = (
            REPORTS_DIR /
            "training_metrics.json"
    )

    training_metrics = {}

    if metrics_path.exists():

        with open(
                metrics_path,
                "r"
        ) as f:

            training_metrics = json.load(f)

    # =========================
    # SUMMARY COUNTS
    # =========================
    malicious_count = int(
        (predictions == 1).sum()
    )

    normal_count = int(
        (predictions == 0).sum()
    )

    # =========================
    # HIGH RISK USERS
    # =========================
    high_risk_users = output[
        output["risk_level"] ==
        "HIGH RISK"
        ]

    # =========================
    # RISK DISTRIBUTION
    # =========================
    risk_distribution = {

        "high": int(
            (
                    output["risk_level"] ==
                    "HIGH RISK"
            ).sum()
        ),

        "medium": int(
            (
                    output["risk_level"] ==
                    "MEDIUM RISK"
            ).sum()
        ),

        "low": int(
            (
                    output["risk_level"] ==
                    "LOW RISK"
            ).sum()
        )
    }

    # =========================
    # SAVE CSV REPORT
    # =========================
    prediction_report_path = (
            REPORTS_DIR /
            "insider_threat_prediction_report.csv"
    )

    output.to_csv(
        prediction_report_path,
        index=False
    )

    # =========================
    # RETURN RESPONSE
    # =========================
    return {

        "reportPath":
            "http://localhost:8000/reports/insider_threat_prediction_report.csv",

        "trainingReportPath":
            "http://localhost:8000/reports/classification_report.txt",

        "trainingMetrics":
            training_metrics,

        "riskDistribution":
            risk_distribution,

        "highRiskCount":
            len(high_risk_users),

        "totalRecords":
            len(output),

        "maliciousCount":
            malicious_count,

        "normalCount":
            normal_count,

        "results":
            output.head(20).to_dict(
                orient="records"
            )
    }
