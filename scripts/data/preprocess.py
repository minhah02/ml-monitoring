"""Preprocess creditcard dataset for training.
- Drop low-value / metadata columns (Time)
- Optional light feature engineering (Amount_log)
- Perform stratified train/test split
- Fit StandardScaler on Amount only (fit on train), transform both
- Save processed CSVs and scaler artifact

This script DOES NOT scale PCA V1..V28 or alter them.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from joblib import dump

RAW_VALIDATED = Path("mlflow_data/validated/creditcard.csv")
PROCESSED_DIR = Path("mlflow_data/processed")
ARTIFACTS_DIR = PROCESSED_DIR / "artifacts"

# features expected (including Time but we'll drop it)
EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def preprocess(save_artifacts: bool = True, test_size: float = 0.2, random_state: int = 42):
    print("📥 [PREPROCESS] Loading validated data...")
    if not RAW_VALIDATED.exists():
        raise FileNotFoundError(f"Validated data not found: {RAW_VALIDATED}")

    df = pd.read_csv(RAW_VALIDATED)
    print(f"📄 [PREPROCESS] Loaded shape: {df.shape}")

    # Validate columns
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"❌ [PREPROCESS] Missing columns: {missing}")

    # Drop Time column (metadata) - low predictive value for model
    if 'Time' in df.columns:
        print("✂️ [PREPROCESS] Dropping 'Time' column (not useful for model)")
        df = df.drop(columns=['Time'])

    # Optional: add Amount_log to help logistic model with skewness
    print("✨ [PREPROCESS] Adding 'Amount_log' feature (log1p of Amount)")
    df['Amount_log'] = np.log1p(df['Amount'])

    # Define features and target
    target = 'Class'
    feature_cols = [c for c in df.columns if c != target]

    X = df[feature_cols]
    y = df[target]

    # Stratified split to keep class ratio
    print("✂️ [PREPROCESS] Performing stratified train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"📊 [PREPROCESS] Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"   [PREPROCESS] Train positives: {int(y_train.sum())}, Test positives: {int(y_test.sum())}")

    # Fit scaler on Amount only (and optionally Amount_log)
    scaler = StandardScaler()
    scaler_cols = ['Amount']

    print("⚙️ [PREPROCESS] Fitting scaler on train['Amount'] and transforming both train/test...")
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[scaler_cols] = scaler.fit_transform(X_train[scaler_cols])
    X_test[scaler_cols] = scaler.transform(X_test[scaler_cols])

    # Save processed data
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"💾 [PREPROCESS] Saving processed datasets to {PROCESSED_DIR} ...")
    X_train.to_csv(PROCESSED_DIR / 'X_train.csv', index=False)
    X_test.to_csv(PROCESSED_DIR / 'X_test.csv', index=False)
    y_train.to_csv(PROCESSED_DIR / 'y_train.csv', index=False)
    y_test.to_csv(PROCESSED_DIR / 'y_test.csv', index=False)

    if save_artifacts:
        scaler_path = ARTIFACTS_DIR / 'scaler_amount.joblib'
        dump(scaler, scaler_path)
        print(f"💾 [PREPROCESS] Saved scaler to {scaler_path}")

        # Save feature list for API and inference
        feat_path = ARTIFACTS_DIR / 'feature_names.json'
        import json
        with open(feat_path, 'w') as f:
            json.dump({'features': feature_cols}, f, indent=2)
        print(f"💾 [PREPROCESS] Saved feature names to {feat_path}")

    print("✅ [PREPROCESS] Completed preprocessing step.")
    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    preprocess()
