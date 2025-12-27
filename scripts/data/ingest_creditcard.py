"""Ingest and validate creditcard.csv
Saves validated copy to mlflow_data/validated/creditcard.csv
"""
from pathlib import Path
import pandas as pd

RAW = Path("mlflow_data/raw/creditcard.csv")
VALIDATED = Path("mlflow_data/validated/creditcard.csv")

REQUIRED_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def load_and_validate(src: Path = RAW, dst: Path = VALIDATED):
    """Load raw CSV, validate required columns, basic NA handling and save validated copy.
    Prints important steps for debugging/tracing.
    """
    print(f"📥 [INGEST] Starting ingestion from: {src}")

    if not src.exists():
        raise FileNotFoundError(f"Raw data not found: {src}")

    df = pd.read_csv(src)
    print(f"📄 [INGEST] Raw dataset loaded: shape={df.shape}")

    # Check required columns
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"❌ [INGEST] Missing required columns: {missing}")

    # Basic dtype corrections
    print("🔧 [INGEST] Converting dtypes for Amount and Class...")
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
    df['Class'] = pd.to_numeric(df['Class'], errors='coerce').astype('Int64')

    # Check NA counts in required cols
    na_counts = df[REQUIRED_COLS].isna().sum()
    total_na = int(na_counts.sum())
    if total_na > 0:
        print(f"⚠️ [INGEST] Found {total_na} missing values in required columns. Filling numeric NAs with 0.")
        df = df.fillna(0)
    else:
        print("✅ [INGEST] No missing values in required columns")

    # Save validated copy
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)

    print(f"💾 [INGEST] Validated data saved to: {dst} (shape={df.shape})")


if __name__ == '__main__':
    load_and_validate()
