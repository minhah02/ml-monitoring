from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from typing import List
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import time
import logging
from datetime import datetime
import os

# Prometheus
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# ============================================
# CONFIGURATION
# ============================================

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
MODEL_NAME = os.getenv("MODEL_NAME", "creditcard_fraud_model")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")

DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", 0.47))

# ============================================
# LOGGING
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("creditcard-api")

# ============================================
# PROMETHEUS METRICS
# ============================================

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "API request latency",
    ["method", "endpoint"]
)

PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total predictions",
    ["model_name", "model_version"]
)

PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Prediction latency",
    ["model_name"]
)

CURRENT_MODEL_VERSION = Gauge(
    "model_version_info",
    "Loaded model version",
    ["model_name", "version"]
)

PREDICTION_PROBA = Histogram(
    "fraud_prediction_probability",
    "Fraud probability distribution",
    buckets=np.linspace(0, 1, 20).tolist()
)

PREDICTION_ERRORS = Counter(
    "model_prediction_errors_total",
    "Prediction errors",
    ["model_name", "error_type"]
)

# ============================================
# SCHEMAS
# ============================================

class PredictionRequest(BaseModel):
    """
    Ordered raw feature vector (NO feature engineering here)
    """
    features: List[float] = Field(
        ...,
        description="Ordered feature vector: [V1, V2, ..., V28, Amount]"
    )


class PredictionResponse(BaseModel):
    fraud: bool
    probability: float
    threshold: float
    model_name: str
    model_version: str
    timestamp: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    uptime_seconds: float

# ============================================
# MODEL MANAGER
# ============================================

class ModelManager:

    def __init__(self):
        self.model = None
        self.model_name = MODEL_NAME
        self.model_version = "unknown"
        self.threshold = DEFAULT_THRESHOLD

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        logger.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")

    def load_model(self):
        try:
            start = time.time()

            model_uri = f"models:/{self.model_name}/{MODEL_STAGE}"
            logger.info(f"Loading model: {model_uri}")

            # self.model = mlflow.pyfunc.load_model(model_uri)
            self.model = mlflow.xgboost.load_model(model_uri)

            client = mlflow.tracking.MlflowClient()
            versions = client.get_latest_versions(self.model_name, stages=[MODEL_STAGE])

            if versions:
                self.model_version = versions[0].version
                run_id = versions[0].run_id
                run = client.get_run(run_id)
                self.threshold = float(
                    run.data.params.get("optimal_threshold", self.threshold)
                )

            CURRENT_MODEL_VERSION.labels(
                model_name=self.model_name,
                version=self.model_version
            ).set(int(self.model_version))

            logger.info(
                f"Model loaded (v{self.model_version}) "
                f"in {time.time() - start:.2f}s | threshold={self.threshold}"
            )
            return True

        except Exception as e:
            logger.error(f"Model load failed: {e}")
            PREDICTION_ERRORS.labels(self.model_name, "load_error").inc()
            return False

    def predict(self, features: List[float]):
        if self.model is None:
            raise RuntimeError("Model not loaded")

        raw_feature_names = [
            "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
            "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
            "V21","V22","V23","V24","V25","V26","V27","V28",
            "Amount"
        ]

        if len(features) != len(raw_feature_names):
            raise ValueError(
                f"Expected {len(raw_feature_names)} features, got {len(features)}"
            )

        data = dict(zip(raw_feature_names, features))

        # 🔑 Feature engineering (MUST match training)
        data["Amount_log"] = np.log1p(data["Amount"])

        df = pd.DataFrame([data])

        start = time.time()
        # proba = float(self.model.predict(df)[0])
        proba = proba = float(self.model.predict_proba(df)[0][1])
        latency = time.time() - start

        # safety clamp
        proba = max(0.0, min(1.0, proba))
        fraud = proba >= self.threshold

        PREDICTION_COUNT.labels(self.model_name, self.model_version).inc()
        PREDICTION_LATENCY.labels(self.model_name).observe(latency)
        PREDICTION_PROBA.observe(proba)

        return fraud, proba, latency

# ============================================
# FASTAPI APP
# ============================================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0"
)

model_manager = ModelManager()
app_start_time = time.time()

@app.middleware("http")
async def track_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)

    REQUEST_COUNT.labels(
        request.method,
        request.url.path,
        response.status_code
    ).inc()

    REQUEST_LATENCY.labels(
        request.method,
        request.url.path
    ).observe(time.time() - start)

    return response

@app.on_event("startup")
async def startup():
    logger.info("Starting Creditcard API...")
    model_manager.load_model()

# ============================================
# ENDPOINTS
# ============================================

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy" if model_manager.model else "unhealthy",
        model_loaded=model_manager.model is not None,
        model_name=model_manager.model_name,
        model_version=model_manager.model_version,
        uptime_seconds=time.time() - app_start_time
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(req: PredictionRequest):
    try:
        fraud, proba, latency = model_manager.predict(req.features)

        return PredictionResponse(
            fraud=fraud,
            probability=proba,
            threshold=model_manager.threshold,
            model_name=model_manager.model_name,
            model_version=model_manager.model_version,
            timestamp=datetime.utcnow().isoformat(),
            latency_ms=latency * 1000
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        PREDICTION_ERRORS.labels(model_manager.model_name, "predict_error").inc()
        raise HTTPException(status_code=500, detail="Prediction failed")

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
