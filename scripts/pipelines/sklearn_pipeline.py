"""
Scikit-learn ML Pipeline for Credit Card Fraud Detection.

This module implements a complete machine learning pipeline using scikit-learn
for the creditcard.csv dataset.

Key points:
- All features are numeric (Time, V1..V28, Amount). V1..V28 are PCA components and
  should NOT be re-scaled. We only scale 'Amount'.
- Target column is 'Class' (0 = normal, 1 = fraud).
- Dataset is highly imbalanced. We use sample_weight (balanced) by default and
  provide an optional SMOTE flag to oversample the training set.
- Pipeline consists of pre-scaling step (Amount) + a classifier. No ColumnTransformer.
"""

import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import dump, load
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# ---- config ----
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("creditcard_pipeline")

MLFLOW_EXPERIMENT = "creditcard_fraud_sklearn"

# ---- Pipeline class ----
class CreditCardPipeline:
    def __init__(self, experiment_name: str = MLFLOW_EXPERIMENT):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        self.scaler = None  # scaler for Amount
        self.pipeline = None
        self.model = None
        self.feature_names = None

    # -------------------------
    # Data preparation utilities
    # -------------------------
    @staticmethod
    def load_data(file_path: str) -> pd.DataFrame:
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        df = pd.read_csv(p)
        return df

    @staticmethod
    def split_X_y(df: pd.DataFrame, target_col: str = "Class"):
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe.")
        X = df.drop(columns=[target_col]).copy()
        y = df[target_col].values
        return X, y

    def scale_amount(self, X_train: pd.DataFrame, X_val: pd.DataFrame = None):
        """
        Fit StandardScaler on X_train['Amount'] and transform train/val (inplace copy).
        Returns transformed copies.
        """
        self.scaler = StandardScaler()
        X_train_scaled = X_train.copy()
        X_train_scaled["Amount"] = self.scaler.fit_transform(X_train[["Amount"]])
        if X_val is not None:
            X_val_scaled = X_val.copy()
            X_val_scaled["Amount"] = self.scaler.transform(X_val[["Amount"]])
        else:
            X_val_scaled = None
        return X_train_scaled, X_val_scaled

    # -------------------------
    # Pipeline / model utils
    # -------------------------
    def create_pipeline(self, model_type: str = "random_forest"):
        models = {
            "logistic_regression": LogisticRegression(random_state=42, max_iter=1000),
            "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
            ),
        }
        if model_type not in models:
            raise ValueError(f"Unsupported model_type: {model_type}. Choose from {list(models.keys())}")
        self.model = models[model_type]
        # Our pipeline only holds the classifier; preprocessing (Amount scaling) is done separately.
        self.pipeline = Pipeline([("classifier", self.model)])
        return self.pipeline

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, model_type: str = "random_forest",
            use_smote: bool = False):
        """
        Fit model pipeline.
        - X_train: DataFrame (features)
        - y_train: 1D numpy array
        - use_smote: if True, apply SMOTE on training set (only on training data)
        """
        # scale Amount
        X_train_scaled, _ = self.scale_amount(X_train)
        self.feature_names = X_train_scaled.columns.tolist()

        # optionally apply SMOTE to training set to balance classes (only if user requests)
        if use_smote:
            logger.info("Applying SMOTE oversampling to training set...")
            sm = SMOTE(random_state=42)
            X_res, y_res = sm.fit_resample(X_train_scaled, y_train)
            X_train_final = X_res
            y_train_final = y_res
            sample_weights = None
            logger.info(f"After SMOTE, train size: {X_train_final.shape}, positives: {int(y_res.sum())}")
        else:
            # use sample weights to account for class imbalance
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            X_train_final = X_train_scaled
            y_train_final = y_train

        # create pipeline
        self.create_pipeline(model_type)

        # fit with sample_weight if present
        fit_kwargs = {}
        if sample_weights is not None:
            fit_kwargs["classifier__sample_weight"] = sample_weights

        logger.info(f"Fitting model: {model_type} ...")
        start = datetime.now()
        self.pipeline.fit(X_train_final, y_train_final, **fit_kwargs)
        elapsed = (datetime.now() - start).total_seconds()
        logger.info(f"Model trained in {elapsed:.2f}s")

        # Log to MLflow
        with mlflow.start_run(run_name=f"{model_type}_train"):
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("use_smote", bool(use_smote))
            mlflow.log_param("n_training_samples", int(len(y_train)))
            mlflow.log_param("n_features", X_train_final.shape[1])
            mlflow.log_param("training_time_sec", elapsed)
            # log model
            mlflow.sklearn.log_model(self.pipeline, artifact_path="sklearn_pipeline")

        return self.pipeline

    # -------------------------
    # Evaluation
    # -------------------------
    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
        """
        Evaluate the trained model on test set.
        Expects scaler to be already fit (from training).
        """
        if self.pipeline is None or self.scaler is None:
            raise ValueError("Model or scaler not initialized. Fit the model first.")

        # scale test Amount
        X_test_scaled = X_test.copy()
        X_test_scaled["Amount"] = self.scaler.transform(X_test[["Amount"]])

        y_proba = self.pipeline.predict_proba(X_test_scaled)[:, 1]
        y_pred = self.pipeline.predict(X_test_scaled)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }

        # Log metrics into MLflow
        with mlflow.start_run(nested=True):
            for k, v in metrics.items():
                mlflow.log_metric(k, float(v))

        # Prints
        print("\n=== Evaluation Results ===")
        for k, v in metrics.items():
            print(f"{k}: {v:.6f}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        return metrics

    # -------------------------
    # Cross validation & tuning
    # -------------------------
    def cross_validate(self, X: pd.DataFrame, y: np.ndarray, cv: int = 5) -> dict:
        """
        Run cross validation using the current pipeline. Note: pipeline must be created.
        """
        if self.pipeline is None:
            raise ValueError("Pipeline not created. Call create_pipeline or fit() first.")

        # scale amount before CV - fit scaler on entire X (warning: slight data leak risk for strict CV,
        # but we do this for convenience; for more strict evaluation, place scaling inside a Pipeline)
        scaler_local = StandardScaler()
        X_local = X.copy()
        X_local["Amount"] = scaler_local.fit_transform(X_local[["Amount"]])

        scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        results = {}
        for score in scoring:
            scores = cross_val_score(self.pipeline, X_local, y, cv=cv, scoring=score, n_jobs=-1)
            results[f"{score}_mean"] = float(scores.mean())
            results[f"{score}_std"] = float(scores.std())

        logger.info("Cross-validation completed")
        return results

    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: np.ndarray,
                              model_type: str = "random_forest", param_grid: dict = None) -> Pipeline:
        """
        Grid search for best hyperparameters.
        """
        # Default grids
        default_grids = {
            "random_forest": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [10, 20, None],
            },
            "gradient_boosting": {
                "classifier__n_estimators": [50, 100],
                "classifier__learning_rate": [0.01, 0.05, 0.1],
                "classifier__max_depth": [3, 5],
            },
            "logistic_regression": {
                "classifier__C": [0.1, 1.0, 10.0],
            },
        }
        grid = param_grid if param_grid is not None else default_grids.get(model_type, None)
        if grid is None:
            raise ValueError(f"No grid available for model_type={model_type}")

        # prepare training data (scale Amount)
        X_train_scaled, _ = self.scale_amount(X_train)

        self.create_pipeline(model_type)

        gs = GridSearchCV(self.pipeline, grid, cv=3, scoring="f1", n_jobs=-1, verbose=1)
        logger.info("Starting GridSearchCV...")
        gs.fit(X_train_scaled, y_train)
        logger.info(f"Best params: {gs.best_params_}")
        # set pipeline to best estimator
        self.pipeline = gs.best_estimator_
        return self.pipeline

    # -------------------------
    # Save / Load
    # -------------------------
    def save_artifacts(self, out_dir: str = "artifacts"):
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        if self.pipeline is None:
            raise ValueError("No trained pipeline to save.")
        # Save pipeline (model)
        model_path = p / "sklearn_pipeline.joblib"
        joblib.dump(self.pipeline, model_path)
        # Save scaler
        scaler_path = p / "scaler_amount.joblib"
        joblib.dump(self.scaler, scaler_path)
        # Save feature names
        feat_path = p / "feature_names.json"
        import json
        with open(feat_path, "w") as f:
            json.dump({"features": self.feature_names}, f, indent=2)
        logger.info(f"Saved artifacts to {p.resolve()}")

    def load_artifacts(self, artifact_dir: str = "artifacts"):
        p = Path(artifact_dir)
        model_path = p / "sklearn_pipeline.joblib"
        scaler_path = p / "scaler_amount.joblib"
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Artifacts not found in provided directory.")
        self.pipeline = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        try:
            import json
            with open(p / "feature_names.json", "r") as f:
                self.feature_names = json.load(f).get("features", None)
        except Exception:
            self.feature_names = None
        logger.info("Loaded pipeline and scaler from artifacts.")

    # -------------------------
    # Predict utilities
    # -------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or self.scaler is None:
            raise ValueError("Pipeline or scaler not loaded. Fit or load first.")
        X_proc = X.copy()
        X_proc["Amount"] = self.scaler.transform(X[["Amount"]])
        return self.pipeline.predict(X_proc)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or self.scaler is None:
            raise ValueError("Pipeline or scaler not loaded. Fit or load first.")
        X_proc = X.copy()
        X_proc["Amount"] = self.scaler.transform(X[["Amount"]])
        return self.pipeline.predict_proba(X_proc)

# -------------------------
# High-level runner
# -------------------------
def run_pipeline(
    data_path: str,
    model_type: str = "random_forest",
    use_smote: bool = False,
    tune: bool = False,
    artifact_dir: str = "artifacts",
):
    cp = CreditCardPipeline()
    df = cp.load_data(data_path)
    X, y = cp.split_X_y(df, target_col="Class")

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    logger.info(f"Data split: train={X_train.shape}, test={X_test.shape}")

    # Fit or tune
    if tune:
        cp.hyperparameter_tuning(X_train, y_train, model_type=model_type)
    else:
        cp.fit(X_train, y_train, model_type=model_type, use_smote=use_smote)

    # Evaluate
    metrics = cp.evaluate(X_test, y_test)

    # Cross-validate on full set (optional)
    cv_results = cp.cross_validate(pd.concat([X_train, X_test]), np.concatenate([y_train, y_test]), cv=5)
    logger.info(f"Cross-validation results: {cv_results}")

    # Save artifacts
    cp.save_artifacts(artifact_dir)
    return cp, metrics, cv_results

# -------------------------
# CLI / main
# -------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train credit card fraud detection pipeline")
    parser.add_argument("--data", type=str, default="mlflow_data/raw/creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--model", type=str, default="random_forest", choices=["random_forest", "gradient_boosting", "logistic_regression"], help="Model type")
    parser.add_argument("--smote", action="store_true", help="Apply SMOTE on training set")
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning (GridSearchCV)")
    parser.add_argument("--artifacts", type=str, default="artifacts", help="Directory to save artifacts")
    args = parser.parse_args()

    logger.info("Starting Credit Card Fraud pipeline")
    cp, metrics, cv = run_pipeline(data_path=args.data, model_type=args.model, use_smote=args.smote, tune=args.tune, artifact_dir=args.artifacts)
    logger.info("Pipeline finished")
