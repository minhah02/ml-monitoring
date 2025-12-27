# scripts/train_creditcard.py
"""
Train & register a Credit Card Fraud Detection model to MLflow (RandomForest example).
- Expects dataset at mlflow_data/creditcard.csv
- Logs model + metrics + artifacts to MLflow (Tracking URI) and uploads artifacts to MinIO.
"""

import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# Config - edit if needed
# ----------------------------
MLFLOW_TRACKING_URI = 'http://localhost:5001'
MODEL_NAME = "creditcard_fraud_model"
EXPERIMENT_NAME = "creditcard_fraud_experiment"

# Configure MinIO S3 for artifacts
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:9000'
os.environ['AWS_ACCESS_KEY_ID'] = 'minio'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minio123'
os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'

print(f"🔧 MLFlow Tracking URI: {MLFLOW_TRACKING_URI}")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
DATA_PATH = os.environ.get("DATA_PATH", "mlflow_data/raw/creditcard.csv")  # local path to CSV

# ----------------------------
# Load data
# ----------------------------
print("Loading dataset:", DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Basic preprocessing
if 'Time' in df.columns:
    df = df.drop(columns=['Time'])  # optional
# Scale Amount
if 'Amount' in df.columns:
    scaler = StandardScaler()
    df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    df = df.drop(columns=['Amount'])
else:
    scaler = None

# Features & target
X = df.drop(columns=['Class'])
y = df['Class']

print("Dataset shape:", X.shape, "Target distribution:", np.bincount(y))

# Train/test split (stratify to preserve class ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train samples:", len(X_train), "Test samples:", len(X_test))

# ----------------------------
# Training
# ----------------------------
mlflow.set_experiment(EXPERIMENT_NAME)
with mlflow.start_run(run_name="rf_creditcard_v1") as run:
    params = {
        "n_estimators": 200,
        "max_depth": 12,
        "random_state": 42,
        "class_weight": "balanced"  # handle class imbalance
    }
    mlflow.log_params(params)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Predictions & probabilities
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Metrics appropriate for imbalanced data
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)  # average precision = PR AUC
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    metrics = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "test_pos_rate": float(np.mean(y_test)),
    }
    mlflow.log_metrics(metrics)

    print("Metrics:", metrics)

    # Save confusion matrix plot as artifact
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig_path = "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    mlflow.log_artifact(fig_path)

    # Feature importance (if applicable)
    fi = None
    try:
        importances = model.feature_importances_
        fi = pd.Series(importances, index=X.columns).sort_values(ascending=False)
        fi_path = "feature_importances.csv"
        fi.to_csv(fi_path, header=True)
        mlflow.log_artifact(fi_path)
    except Exception as e:
        print("Could not compute feature importances:", e)

    # Log model with signature and input example
    input_example = X_train.head(5)
    # For signature, use input -> predicted probability (1-d array); mlflow will accept
    signature = infer_signature(input_example, model.predict_proba(input_example))
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=MODEL_NAME,
        signature=signature,
        input_example=input_example
    )

    run_id = run.info.run_id
    print("Run id:", run_id)

# ----------------------------
# Promote to Production
# ----------------------------
client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
# Get versions in None (unassigned) stage (most likely the new one)
model_versions = client.get_latest_versions(name=MODEL_NAME, stages=["None"])
if model_versions:
    version = model_versions[0].version
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True
    )
    print(f"Promoted model {MODEL_NAME} version {version} to Production")
else:
    print("No model version found to promote. Check MLflow UI.")

print("✅ Training model and registration completed.")
