import os
import time
import json
import requests
import pandas as pd
from tqdm import tqdm
from statistics import mean, stdev

API_URL = os.getenv("PREDICTION_URL", "http://localhost:8000/predict")
DRIFT_URL = os.getenv("EVIDENTLY_URL", "http://localhost:8001/analyze")

# ============================================================
# Load data (X_test - dữ liệu thật)
# ============================================================
df = pd.read_csv("../mlflow_data/processed/X_test.csv")
# Drop "Amount_log" if exists 
if "Amount_log" in df.columns:
    df = df.drop(columns=["Amount_log"])
# Lấy 1000 mẫu đầu tiên để test
df = df.head(1000)
print(f"📌 Loaded X_test samples: {df.shape}")

records = df.to_dict(orient="records")

latencies = []
predictions = []
fraud_count = 0

print("\n🚀 Sending real samples to API...\n")

for i, sample in enumerate(tqdm(records, desc="Sending")):
    payload = {"features": list(sample.values())}

    start = time.time()
    try:
        res = requests.post(API_URL, json=payload, timeout=5)
        latency = time.time() - start
        latencies.append(latency)

        if res.status_code == 200:
            res = res.json()
            predictions.append(res.get("probability", None))  # lấy proba
            latencies.append(res.get("latency_ms", None))     # record latency
            if res.get("fraud", True):
                print(f"⚠️ Fraud detected for sample {i} with proba {res.get('probability', 0):.4f}")

        else:
            print(f"❌ Error [{res.status_code}]: {res.text}")

    except Exception as e:
        print(f"❌ Request error: {e}")
        predictions.append(None)
        latencies.append(None)

# =====================================================
# 📊 RESULT SUMMARY
# =====================================================
valid_lat = [x for x in latencies if x is not None]
valid_pred = [x for x in predictions if x is not None]
fraud_pred = sum([1 for p in valid_pred if p > 0.47])

print("\n================= 📊 TEST RESULT 📊 =================")
print(f"Total samples sent:     {len(df)}")
print(f"Avg latency:            {mean(valid_lat)/1000:.4f}s")
print(f"Min/Max latency:        {min(valid_lat)/1000:.4f}s / {max(valid_lat)/1000:.4f}s")
print(f"Fraud detected:         {fraud_pred}")
print(f"Mean prediction score:  {mean(valid_pred):.4f}")
print("====================================================\n")

# =====================================================
# 🚨 GỢI Ý TIẾP THEO
# =====================================================
print("⚡ Done! Nếu bạn muốn test drift score thực tế:")
print("   → gửi dữ liệu này tiếp sang `/log_data` hoặc `/drift` endpoint.")
print("====================================================")
try:
    response = requests.post(DRIFT_URL,
                                json={"window_size": 100, "threshold": 0.47}, timeout=150)
    if response.status_code == 200:
        result = response.json()
        print("Drift Analysis Results:")
        print(f"  Drift Detected:      {result.get('drift_detected', False)}")
        print(f"  Drift Score:         {result.get('drift_score', 0):.3f}")
        print(f"  Drifted Features:    {result.get('drifted_count', 0)}")
        if result.get('drifted_features'):
            print(f"  Features: {', '.join(result['drifted_features'])}")
        print(f"  Report: {result.get('report_filename', 'N/A')}")
    else:
        print(f"❌ Drift analysis error [{response.status_code}]: {response.text}")
except Exception as e:
    print(f"❌ Drift analysis request error: {e}")