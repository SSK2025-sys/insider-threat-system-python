import pandas as pd
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from pathlib import Path

# =========================
# LOAD DATASET
# =========================
data = pd.read_csv(
    "insider_threat_clean_dataset_cleaned.csv"
)

print("Dataset shape:", data.shape)

# =========================
# FEATURES + TARGET
# =========================
y = data["is_malicious"]
X = data.drop("is_malicious", axis=1)

# =========================
# ENCODE DATA
# =========================
X = pd.get_dummies(X, drop_first=True)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# =========================
# TRAIN MODEL
# =========================
model.fit(X_train, y_train)

# =========================
# PREDICTIONS
# =========================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =========================
# METRICS
# — Use weighted averages for dashboard display (represents full model health)
# — Also capture per-class (class 1 = malicious) for detail
# =========================
accuracy = accuracy_score(y_test, y_pred)

# Weighted averages — best single numbers for a dashboard
precision_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall_weighted    = recall_score(y_test, y_pred,    average="weighted", zero_division=0)
f1_weighted        = f1_score(y_test, y_pred,        average="weighted", zero_division=0)

# Per-class (malicious = class 1) — for detailed breakdown
precision_malicious = precision_score(y_test, y_pred, average="binary", zero_division=0)
recall_malicious    = recall_score(y_test, y_pred,    average="binary", zero_division=0)
f1_malicious        = f1_score(y_test, y_pred,        average="binary", zero_division=0)

# ROC-AUC
roc_auc = roc_auc_score(y_test, y_prob)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

# =========================
# FEATURE IMPORTANCE
# =========================
importance_df = pd.DataFrame({
    "feature":    X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

# =========================
# SAVE TRAINING COLUMNS
# =========================
joblib.dump(X.columns.tolist(), "training_columns.pkl")

# =========================
# METRICS OBJECT (FOR FRONTEND)
# Keys must match exactly what the HTML template reads
# =========================
metrics = {
    # Primary dashboard metrics (weighted averages — show overall model health)
    "accuracy":  round(accuracy, 4),
    "precision": round(precision_weighted, 4),
    "recall":    round(recall_weighted, 4),
    "f1Score":   round(f1_weighted, 4),
    "rocAuc":    round(roc_auc, 4),

    # Per-class breakdown (malicious class)
    "precision_malicious": round(precision_malicious, 4),
    "recall_malicious":    round(recall_malicious, 4),
    "f1_malicious":        round(f1_malicious, 4),

    # Dataset info
    "datasetShape":    list(data.shape),
    "trainingSamples": len(X_train),
    "testSamples":     len(X_test),

    # Confusion matrix — keys must match HTML: truePositive, trueNegative, etc.
    "confusionMatrix": {
        "truePositive":  int(tp),
        "trueNegative":  int(tn),
        "falsePositive": int(fp),
        "falseNegative": int(fn)
    },

    # Top 10 features — keys must match HTML: feature, importance
    "topFeatures": importance_df.head(10).to_dict(orient="records")
}

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "insider_rf_model.pkl")

# =========================
# REPORT FOLDER
# =========================
BASE_DIR    = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# =========================
# TXT REPORT — complete, all metrics included
# =========================
txt_report_path = REPORTS_DIR / "classification_report.txt"

with open(txt_report_path, "w") as f:

    f.write("=====================================\n")
    f.write(" INSIDER THREAT MODEL REPORT\n")
    f.write("=====================================\n\n")

    f.write(f"Dataset shape:     {data.shape}\n")
    f.write(f"Training samples:  {len(X_train)}\n")
    f.write(f"Test samples:      {len(X_test)}\n\n")

    f.write("MODEL PERFORMANCE\n")
    f.write("-------------------------------------\n")
    f.write(f"Accuracy:           {accuracy:.4f}\n")
    f.write(f"Precision (weighted): {precision_weighted:.4f}\n")
    f.write(f"Recall    (weighted): {recall_weighted:.4f}\n")
    f.write(f"F1 Score  (weighted): {f1_weighted:.4f}\n")
    f.write(f"ROC-AUC:              {roc_auc:.4f}\n\n")

    f.write("MALICIOUS CLASS METRICS\n")
    f.write("-------------------------------------\n")
    f.write(f"Precision (class 1): {precision_malicious:.4f}\n")
    f.write(f"Recall    (class 1): {recall_malicious:.4f}\n")
    f.write(f"F1 Score  (class 1): {f1_malicious:.4f}\n\n")

    f.write("CONFUSION MATRIX\n")
    f.write("-------------------------------------\n")
    f.write(f"True Positive:  {tp}\n")
    f.write(f"True Negative:  {tn}\n")
    f.write(f"False Positive: {fp}\n")
    f.write(f"False Negative: {fn}\n\n")

    f.write("CLASSIFICATION BREAKDOWN\n")
    f.write("-------------------------------------\n")
    f.write(classification_report(y_test, y_pred, zero_division=0))

    f.write("\n=====================================\n")
    f.write(" TOP 10 THREAT INDICATORS\n")
    f.write("=====================================\n")
    f.write(importance_df.head(10).to_string(index=False))

    f.write("\n\n=====================================\n")
    f.write(" END OF REPORT\n")
    f.write("=====================================\n")

# =========================
# JSON REPORT (FOR DASHBOARD)
# =========================
json_report_path = REPORTS_DIR / "training_metrics.json"

with open(json_report_path, "w") as f:
    json.dump(metrics, f, indent=4)

# =========================
# DONE
# =========================
print("\n✅ Training completed successfully")
print(f"   Accuracy:            {accuracy:.4f}")
print(f"   Precision (weighted): {precision_weighted:.4f}")
print(f"   Recall    (weighted): {recall_weighted:.4f}")
print(f"   F1 Score  (weighted): {f1_weighted:.4f}")
print(f"   ROC-AUC:             {roc_auc:.4f}")
print(f"   TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"\n   Model saved:   insider_rf_model.pkl")
print(f"   Metrics JSON:  {json_report_path}")
print(f"   TXT Report:    {txt_report_path}")
