import pandas as pd
import requests
import json
from pathlib import Path

# =====================================================
# 1️⃣ Load correct reference data (processed training)
# =====================================================
df = pd.read_csv("mlflow_data/processed/X_train.csv")

# Random 20000 samples
df = df.sample(n=20000, random_state=42)

print("📊 Loaded processed training set for reference:")
print(df.head())
print("Shape:", df.shape)

# =====================================================
# 2️⃣ Save CSV for management / backup
# =====================================================
reference_csv_path = Path("mlflow_data/reference/reference_processed.csv")
reference_csv_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(reference_csv_path, index=False)
print(f"💾 Saved: {reference_csv_path.resolve()}")

# =====================================================
# 3️⃣ Convert & POST to Evidently
# =====================================================
payload = {
    "data": df.to_dict(orient="records"),
    "description": "Reference baseline from scaled + processed training data"
}

url = "http://localhost:8001/reference"

res = requests.post(url, json=payload)
if res.status_code == 200:
    print("🚀 Uploaded reference successfully!", res.json())
else:
    print("❌ Upload failed:", res.status_code, res.text)
