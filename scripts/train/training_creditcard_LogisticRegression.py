"""Train Logistic Regression on creditcard data and register to MLflow.
This script assumes preprocess step has produced X_train/X_test/y_train/y_test
and saved a scaler artifact.

Key choices for imbalanced dataset:
- Drop 'Time' in preprocessing
- Use class_weight='balanced'
- Use liblinear solver for binary logistic regression
- Increase max_iter to ensure convergence
- Log PR-AUC (average_precision_score) in addition to ROC-AUC
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from mlflow.models.signature import infer_signature
from joblib import dump

# -----------------------
# Configuration (env)
# -----------------------
MLFLOW_TRACKING_URI = os.environ.get('MLFLOW_TRACKING_URI', 'http://localhost:5001')
# MinIO S3 config for MLflow artifacts - keep same keys as README
os.environ['MLFLOW_S3_ENDPOINT_URL'] = os.environ.get('MLFLOW_S3_ENDPOINT_URL', 'http://localhost:9000')
os.environ['AWS_ACCESS_KEY_ID'] = os.environ.get('AWS_ACCESS_KEY_ID', 'minio')
os.environ['AWS_SECRET_ACCESS_KEY'] = os.environ.get('AWS_SECRET_ACCESS_KEY', 'minio123')
os.environ['MLFLOW_S3_IGNORE_TLS'] = os.environ.get('MLFLOW_S3_IGNORE_TLS', 'true')

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
EXPERIMENT_NAME = os.environ.get('MLFLOW_EXPERIMENT', 'creditcard_fraud_experiments')
MODEL_NAME = os.environ.get('MODEL_NAME', 'creditcard_fraud_model')

# Paths
PROCESSED_DIR = Path('mlflow_data/processed')
ARTIFACTS_DIR = PROCESSED_DIR / 'artifacts'
LOCAL_SAVE_DIR = Path('artifacts/models')
LOCAL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------
# Load processed data
# -----------------------
print("📂 [TRAIN] Loading processed data...")
X_train = pd.read_csv(PROCESSED_DIR / 'X_train.csv')
X_test  = pd.read_csv(PROCESSED_DIR / 'X_test.csv')
y_train = pd.read_csv(PROCESSED_DIR / 'y_train.csv').squeeze()
y_test  = pd.read_csv(PROCESSED_DIR / 'y_test.csv').squeeze()

print(f"📊 [TRAIN] X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"   [TRAIN] y_train positives: {int(y_train.sum())}, y_test positives: {int(y_test.sum())}")

# -----------------------
# Build model
# -----------------------
print("🤖 [TRAIN] Building LogisticRegression with tuned params for imbalanced data...")
model_params = {
    'penalty': 'l2',
    'C': 0.5,                    # regularization strength inverse
    'solver': 'liblinear',       # reliable for binary problems
    'class_weight': 'balanced',  # handle imbalance
    'max_iter': 5000,
    'random_state': 42
}
clf = LogisticRegression(**model_params)

# -----------------------
# Train & Evaluate
# -----------------------
print("🏃 [TRAIN] Starting training...")
clf.fit(X_train, y_train)

print("✅ [TRAIN] Model training finished. Evaluating on test set...")
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

print("📈 [TRAIN] Evaluation metrics:")
print(f"   Precision: {precision:.6f}")
print(f"   Recall:    {recall:.6f}")
print(f"   F1:        {f1:.6f}")
print(f"   ROC-AUC:   {roc_auc:.6f}")
print(f"   PR-AUC:    {pr_auc:.6f}")

# -----------------------
# MLflow Logging & Register
# -----------------------
print(f"📡 [MLFLOW] Logging run to MLflow at {MLFLOW_TRACKING_URI} (experiment: {EXPERIMENT_NAME})")
mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name='logreg_creditcard_v1') as run:
    mlflow.log_params(model_params)
    mlflow.log_metric('precision', float(precision))
    mlflow.log_metric('recall', float(recall))
    mlflow.log_metric('f1', float(f1))
    mlflow.log_metric('roc_auc', float(roc_auc))
    mlflow.log_metric('pr_auc', float(pr_auc))

    # signature: input schema inference
    signature = infer_signature(X_train, clf.predict(X_train))

    print("💾 [MLFLOW] Logging model artifact and registering model name: {}".format(MODEL_NAME))
    mlflow.sklearn.log_model(
        sk_model=clf,
        artifact_path='sklearn_model',
        registered_model_name=MODEL_NAME,
        signature=signature,
        input_example=X_train.iloc[:5]
    )

    run_id = run.info.run_id
    print(f"🔖 [MLFLOW] Run saved. run_id={run_id}")

# Also save local copies for quick load fallback
print("💾 [TRAIN] Saving local copies of model and scaler (for quick dev load)...")
local_model_path = LOCAL_SAVE_DIR / 'logreg_creditcard.joblib'
dump(clf, local_model_path)
print(f"   Saved local model to: {local_model_path}")

# -----------------------
# Promote latest registered version to Production
# -----------------------
from mlflow.tracking import MlflowClient
client = MlflowClient()

print("🚀 [REGISTRY] Checking for newly registered versions to promote to Production...")
# find latest versions in 'None' stage (unmanaged newly registered ones)
versions = client.get_latest_versions(MODEL_NAME, stages=['None'])
if versions:
    ver = versions[0].version
    print(f"📌 [REGISTRY] Promoting model {MODEL_NAME} version {ver} to Production...")
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=ver,
        stage='Production',
        archive_existing_versions=True
    )
    print(f"✅ [REGISTRY] Model {MODEL_NAME} v{ver} moved to Production.")
else:
    print("⚠️ [REGISTRY] No new model versions found in 'None' stage to promote.")

print("🎉 [TRAIN] Training -> MLflow -> Registry flow completed.")
