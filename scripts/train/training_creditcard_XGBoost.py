"""
============================================
TRAIN & REGISTER XGBOOST MODEL (CREDITCARD)
============================================

This script:
1. Loads processed creditcard dataset
2. Performs GridSearch tuning for XGBoost
3. Trains the best model
4. Finds optimal threshold using F2-score (focus on Recall)
5. Logs metrics & artifacts to MLflow
6. Registers model to MLflow Registry (MinIO backend)
7. Promotes to Production
"""

import os
import mlflow
import mlflow.sklearn
import mlflow.xgboost

import numpy as np
import pandas as pd

from tqdm import tqdm
from pathlib import Path

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    make_scorer, fbeta_score
)

from xgboost import XGBClassifier
from mlflow.tracking import MlflowClient


# ============================================================
#      CONFIG
# ============================================================

MLFLOW_TRACKING_URI = "http://localhost:5001"
MODEL_NAME = "creditcard_fraud_model"
EXPERIMENT_NAME = "creditcard_fraud_experiments"

os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ["AWS_ACCESS_KEY_ID"] = "minio"
os.environ["AWS_SECRET_ACCESS_KEY"] = "minio123"
os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

DATA_DIR = Path("mlflow_data/processed")


# ============================================================
#      LOAD DATA
# ============================================================

print("📂 Loading processed creditcard dataset...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

print(f"   🟢 Train size: {len(X_train)}")
print(f"   🔵 Test size:  {len(X_test)}")


# ============================================================
#      FIND BEST THRESHOLD USING F2-SCORE
# ============================================================

def find_best_threshold(y_true, y_proba):
    """Finds best threshold maximizing F2-score (more recall)."""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_f2 = -1
    best_t = 0.5

    # for t in thresholds:
    for t in tqdm(thresholds, desc="Finding Threshold", ncols=90):
        pred = (y_proba >= t).astype(int)
        f2 = fbeta_score(y_true, pred, beta=2)
        if f2 > best_f2:
            best_f2 = f2
            best_t = t

    return best_t, best_f2


# ============================================================
#      TRAIN + GRIDSEARCH + MLFLOW LOGGING
# ============================================================

def train_and_log_xgboost():
    print("\n🚀 Starting XGBoost training with GridSearch tuning...")

    param_grid = {
        "n_estimators": [150, 250],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "scale_pos_weight": [10, 20, 30],  # imbalance handling
    }

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )

    print("🔍 Running GridSearch...")
    scorer = make_scorer(fbeta_score, beta=2)
    grid = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        scoring=scorer,
        cv=3,
        n_jobs=1,
        verbose=0
    )
    grid.fit(X_train, y_train)

    print(f"   ✅ Best params: {grid.best_params_}")

    best_model = grid.best_estimator_

    print("\n🏋️ Training best XGBoost model on full training set...")
    best_model.fit(X_train, y_train)

    # Predict probabilities
    y_proba = best_model.predict_proba(X_test)[:, 1]

    print("\n🎯 Finding optimal threshold using F2-score...")
    best_threshold, best_f2 = find_best_threshold(y_test, y_proba)
    print(f"   🔥 Best threshold = {best_threshold:.4f}")
    print(f"   🔥 Best F2-score = {best_f2:.4f}")

    # Apply threshold
    y_pred = (y_proba >= best_threshold).astype(int)

    # Compute metrics
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print("\n📊 Final Metrics (XGBoost):")
    print(f"   Precision: {precision:.6f}")
    print(f"   Recall:    {recall:.6f}")
    print(f"   F1:        {f1:.6f}")
    print(f"   ROC-AUC:   {roc_auc:.6f}")
    print(f"   PR-AUC:    {pr_auc:.6f}")

    # --------------------------------------------------------
    # LOG TO MLflow
    # --------------------------------------------------------

    with mlflow.start_run(run_name="xgboost_fraud_detector") as run:

        mlflow.log_params(grid.best_params_)
        mlflow.log_metrics({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "optimal_threshold": best_threshold,
            "best_f2": best_f2
        })

        # Log model
        print("\n📦 Logging model to MLflow Registry...")
        mlflow.xgboost.log_model(
            best_model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_train.iloc[:5],
            signature=mlflow.models.infer_signature(X_train, best_model.predict(X_train))
        )

        run_id = run.info.run_id
        print(f"   📌 MLflow Run ID: {run_id}")

    return run_id


# ============================================================
#      PROMOTE MODEL TO PRODUCTION
# ============================================================

def promote_to_production():
    print("\n🚀 Promoting latest model to Production...")

    client = MlflowClient()
    versions = client.get_latest_versions(MODEL_NAME, stages=["None"])

    if len(versions) == 0:
        print("❌ No un-staged model versions found.")
        return

    version = versions[0].version

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True
    )

    print(f"✅ Model promoted: {MODEL_NAME} (v{version}) → Production")


# ============================================================
#      MAIN
# ============================================================

if __name__ == "__main__":
    run_id = train_and_log_xgboost()
    promote_to_production()
    print("\n🎉 XGBoost pipeline completed successfully!\n")
