# """
# ============================================
# EVIDENTLY AI - DRIFT DETECTION SERVICE
# ============================================

# This service provides:
# 1. Data drift detection
# 2. Model performance monitoring
# 3. Report generation
# 4. Prometheus metrics exposure
# """

# from fastapi import FastAPI, HTTPException, BackgroundTasks
# from fastapi.responses import HTMLResponse, JSONResponse
# from pydantic import BaseModel, Field
# from typing import List, Dict, Any, Optional
# import pandas as pd
# import numpy as np
# import logging
# import os
# import json
# from datetime import datetime
# from pathlib import Path

# # Evidently imports
# from evidently.report import Report
# from evidently.metric_preset import DataDriftPreset, DataQualityPreset
# from evidently.metrics import DatasetDriftMetric, ColumnDriftMetric
# from evidently.test_suite import TestSuite
# from evidently.tests import TestColumnDrift, TestShareOfDriftedColumns

# # Prometheus metrics
# from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
# from starlette.responses import Response

# # ============================================
# # CONFIGURATION
# # ============================================

# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)

# # Directories
# REPORTS_DIR = Path("/app/reports")
# DATA_DIR = Path("/app/data")
# REFERENCE_DIR = Path("/app/reference")

# # Create directories if they don't exist
# REPORTS_DIR.mkdir(exist_ok=True)
# DATA_DIR.mkdir(exist_ok=True)
# REFERENCE_DIR.mkdir(exist_ok=True)

# # ============================================
# # PROMETHEUS METRICS
# # ============================================

# # Drift metrics
# DRIFT_DETECTED = Gauge(
#     'evidently_data_drift_detected',
#     'Whether data drift is detected (1=yes, 0=no)'
# )

# DRIFT_SCORE = Gauge(
#     'evidently_drift_score',
#     'Overall drift score',
# )

# FEATURE_DRIFT = Gauge(
#     'evidently_feature_drift',
#     'Drift detected per feature',
#     ['feature_name']
# )

# DRIFTED_FEATURES_COUNT = Gauge(
#     'evidently_drifted_features_count',
#     'Number of features with detected drift'
# )

# # Analysis metrics
# ANALYSIS_COUNT = Counter(
#     'evidently_analysis_total',
#     'Total number of drift analyses performed'
# )

# ANALYSIS_DURATION = Histogram(
#     'evidently_analysis_duration_seconds',
#     'Time taken to perform drift analysis',
#     buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
# )

# # Data quality metrics
# MISSING_VALUES = Gauge(
#     'evidently_missing_values_ratio',
#     'Ratio of missing values',
#     ['feature_name']
# )

# # ============================================
# # PYDANTIC MODELS
# # ============================================

# class PredictionData(BaseModel):
#     """Single prediction data point"""
#     features: Dict[str, float]
#     prediction: Optional[float] = None
#     timestamp: Optional[str] = None
#     model_version: Optional[str] = None

# class BatchPredictionData(BaseModel):
#     """Batch of prediction data"""
#     data: List[Dict[str, Any]]
#     feature_names: Optional[List[str]] = None

# class DriftAnalysisRequest(BaseModel):
#     """Request to trigger drift analysis"""
#     window_size: Optional[int] = Field(100, description="Number of recent samples to analyze")
#     threshold: Optional[float] = Field(0.1, description="Drift detection threshold")

# class ReferenceDataRequest(BaseModel):
#     """Request to update reference data"""
#     data: List[Dict[str, Any]]
#     feature_names: List[str]
#     description: Optional[str] = None

# class HealthResponse(BaseModel):
#     """Health check response"""
#     status: str
#     reference_data_loaded: bool
#     production_data_count: int
#     last_analysis: Optional[str]
#     reports_count: int

# # ============================================
# # DATA STORAGE (In-Memory for now)
# # ============================================

# class DataStore:
#     """Simple in-memory data storage"""
    
#     def __init__(self):
#         self.reference_data: Optional[pd.DataFrame] = None
#         self.production_data: List[Dict] = []
#         self.last_analysis_time: Optional[datetime] = None
#         self.reference_metadata: Dict = {}
        
#         # Load reference data if exists
#         self._load_reference_data()
    
#     def _load_reference_data(self):
#         """Load reference data from disk if available"""
#         reference_file = REFERENCE_DIR / "reference_data.csv"
#         metadata_file = REFERENCE_DIR / "metadata.json"
        
#         if reference_file.exists():
#             try:
#                 self.reference_data = pd.read_csv(reference_file)
#                 logger.info(f"✅ Loaded reference data: {len(self.reference_data)} samples")
                
#                 if metadata_file.exists():
#                     with open(metadata_file, 'r') as f:
#                         self.reference_metadata = json.load(f)
#                         logger.info(f"📋 Reference metadata: {self.reference_metadata.get('description', 'N/A')}")
#             except Exception as e:
#                 logger.error(f"❌ Failed to load reference data: {e}")
    
#     def save_reference_data(self, data: pd.DataFrame, metadata: Dict = None):
#         """Save reference data to disk"""
#         try:
#             reference_file = REFERENCE_DIR / "reference_data.csv"
#             data.to_csv(reference_file, index=False)
            
#             if metadata:
#                 metadata_file = REFERENCE_DIR / "metadata.json"
#                 with open(metadata_file, 'w') as f:
#                     json.dump(metadata, f, indent=2)
            
#             self.reference_data = data
#             self.reference_metadata = metadata or {}
#             logger.info(f"✅ Saved reference data: {len(data)} samples")
#         except Exception as e:
#             logger.error(f"❌ Failed to save reference data: {e}")
#             raise
    
#     def add_production_data(self, data: Dict):
#         """Add production data point"""
#         self.production_data.append(data)
        
#         # Keep only last 10000 samples to avoid memory issues
#         if len(self.production_data) > 10000:
#             self.production_data = self.production_data[-10000:]
    
#     def get_production_dataframe(self, window_size: Optional[int] = None) -> pd.DataFrame:
#         """Get production data as DataFrame"""
#         if not self.production_data:
#             return pd.DataFrame()
        
#         data = self.production_data[-window_size:] if window_size else self.production_data
#         return pd.DataFrame(data)
    
#     def clear_production_data(self):
#         """Clear production data"""
#         self.production_data = []
#         logger.info("🗑️ Cleared production data")

# # Initialize data store
# data_store = DataStore()

# # ============================================
# # FASTAPI APP
# # ============================================

# app = FastAPI(
#     title="Evidently AI - Drift Detection Service",
#     description="Data drift detection and model monitoring service",
#     version="1.0.0"
# )

# app_start_time = datetime.now()

# # ============================================
# # ENDPOINTS
# # ============================================

# @app.get("/")
# async def root():
#     """Root endpoint"""
#     return {
#         "service": "Evidently AI - Drift Detection",
#         "version": "1.0.0",
#         "status": "running",
#         "endpoints": {
#             "health": "/health",
#             "metrics": "/metrics",
#             "capture": "/capture (POST)",
#             "analyze": "/analyze (POST)",
#             "reports": "/reports",
#             "reference": "/reference (GET/POST)"
#         }
#     }

# @app.get("/health", response_model=HealthResponse)
# async def health_check():
#     """Health check endpoint"""
#     reports = list(REPORTS_DIR.glob("*.html"))
    
#     return HealthResponse(
#         status="healthy",
#         reference_data_loaded=data_store.reference_data is not None,
#         production_data_count=len(data_store.production_data),
#         last_analysis=data_store.last_analysis_time.isoformat() if data_store.last_analysis_time else None,
#         reports_count=len(reports)
#     )

# @app.post("/capture")
# async def capture_prediction(data: PredictionData):
#     """Capture a single prediction for drift monitoring"""
#     try:
#         # Add timestamp if not provided
#         if not data.timestamp:
#             data.timestamp = datetime.now().isoformat()
        
#         # Convert to dict and store
#         data_dict = {
#             **data.features,
#             'prediction': data.prediction,
#             'timestamp': data.timestamp,
#             'model_version': data.model_version
#         }
        
#         data_store.add_production_data(data_dict)
        
#         return {
#             "status": "success",
#             "message": "Data captured successfully",
#             "total_samples": len(data_store.production_data)
#         }
    
#     except Exception as e:
#         logger.error(f"Error capturing data: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/capture/batch")
# async def capture_batch(data: BatchPredictionData):
#     """Capture batch of predictions"""
#     try:
#         for item in data.data:
#             data_store.add_production_data(item)
        
#         return {
#             "status": "success",
#             "message": f"Captured {len(data.data)} samples",
#             "total_samples": len(data_store.production_data)
#         }
    
#     except Exception as e:
#         logger.error(f"Error capturing batch: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/analyze")
# async def analyze_drift(
#     request: DriftAnalysisRequest = DriftAnalysisRequest(),
#     background_tasks: BackgroundTasks = BackgroundTasks()
# ):
#     """Trigger drift analysis"""
#     try:
#         # Check if reference data is available
#         if data_store.reference_data is None:
#             raise HTTPException(
#                 status_code=400,
#                 detail="Reference data not loaded. Please upload reference data first."
#             )
        
#         # Get production data
#         production_df = data_store.get_production_dataframe(request.window_size)
        
#         if len(production_df) == 0:
#             raise HTTPException(
#                 status_code=400,
#                 detail="No production data available for analysis"
#             )
        
#         logger.info(f"🔍 Starting drift analysis...")
#         logger.info(f"   Reference samples: {len(data_store.reference_data)}")
#         logger.info(f"   Production samples: {len(production_df)}")
        
#         # Perform drift analysis
#         import time
#         start_time = time.time()
        
#         result = perform_drift_analysis(
#             reference_data=data_store.reference_data,
#             current_data=production_df,
#             threshold=request.threshold
#         )
        
#         duration = time.time() - start_time
        
#         # Update metrics
#         ANALYSIS_COUNT.inc()
#         ANALYSIS_DURATION.observe(duration)
#         data_store.last_analysis_time = datetime.now()
        
#         logger.info(f"✅ Analysis completed in {duration:.2f}s")
        
#         return result
    
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"❌ Error during drift analysis: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/reference")
# async def get_reference_info():
#     """Get reference data information"""
#     if data_store.reference_data is None:
#         return {
#             "loaded": False,
#             "message": "No reference data loaded"
#         }
    
#     return {
#         "loaded": True,
#         "samples": len(data_store.reference_data),
#         "features": list(data_store.reference_data.columns),
#         "metadata": data_store.reference_metadata
#     }

# @app.post("/reference")
# async def upload_reference_data(request: ReferenceDataRequest):
#     """Upload reference data"""
#     try:
#         # Convert to DataFrame
#         df = pd.DataFrame(request.data)
        
#         # Validate
#         if len(df) == 0:
#             raise HTTPException(status_code=400, detail="Empty dataset provided")
        
#         # Save reference data
#         metadata = {
#             "description": request.description or "Reference dataset",
#             "uploaded_at": datetime.now().isoformat(),
#             "samples": len(df),
#             "features": request.feature_names or list(df.columns)
#         }
        
#         data_store.save_reference_data(df, metadata)
        
#         return {
#             "status": "success",
#             "message": "Reference data uploaded successfully",
#             "samples": len(df),
#             "features": list(df.columns)
#         }
    
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Error uploading reference data: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/reports")
# async def list_reports():
#     """List all available reports"""
#     reports = sorted(REPORTS_DIR.glob("*.html"), key=lambda x: x.stat().st_mtime, reverse=True)
    
#     return {
#         "count": len(reports),
#         "reports": [
#             {
#                 "filename": r.name,
#                 "created": datetime.fromtimestamp(r.stat().st_mtime).isoformat(),
#                 "size_kb": round(r.stat().st_size / 1024, 2),
#                 "url": f"/reports/{r.name}"
#             }
#             for r in reports
#         ]
#     }

# @app.get("/reports/{report_name}", response_class=HTMLResponse)
# async def get_report(report_name: str):
#     """Get specific report"""
#     report_path = REPORTS_DIR / report_name
    
#     if not report_path.exists():
#         raise HTTPException(status_code=404, detail="Report not found")
    
#     return report_path.read_text()

# @app.delete("/production-data")
# async def clear_production_data():
#     """Clear production data"""
#     data_store.clear_production_data()
#     return {"status": "success", "message": "Production data cleared"}

# @app.get("/metrics")
# async def metrics():
#     """Prometheus metrics endpoint"""
#     return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

# # ============================================
# # DRIFT ANALYSIS LOGIC
# # ============================================

# def perform_drift_analysis(
#     reference_data: pd.DataFrame,
#     current_data: pd.DataFrame,
#     threshold: float = 0.1
# ) -> Dict[str, Any]:
#     """Perform drift analysis using Evidently"""
    
#     try:
#         # Align columns
#         common_cols = list(set(reference_data.columns) & set(current_data.columns))
        
#         # Remove non-numeric columns and metadata columns
#         exclude_cols = ['prediction', 'timestamp', 'model_version']
#         feature_cols = [col for col in common_cols if col not in exclude_cols]
        
#         if not feature_cols:
#             raise ValueError("No common features found between reference and current data")
        
#         ref_df = reference_data[feature_cols].copy()
#         curr_df = current_data[feature_cols].copy()
        
#         logger.info(f"   Analyzing {len(feature_cols)} features: {feature_cols}")
        
#         # Create report
#         report = Report(metrics=[
#             DataDriftPreset(),
#             DataQualityPreset()
#         ])
        
#         # Run report
#         report.run(reference_data=ref_df, current_data=curr_df)
        
#         # Extract metrics
#         report_dict = report.as_dict()
        
#         # Parse results
#         drift_detected = False
#         drifted_features = []
#         drift_scores = {}
        
#         # Extract drift information from metrics
#         for metric in report_dict.get('metrics', []):
#             if metric.get('metric') == 'DatasetDriftMetric':
#                 result = metric.get('result', {})
#                 drift_detected = result.get('dataset_drift', False)
#                 drift_score = result.get('share_of_drifted_columns', 0)
                
#                 # Get per-feature drift
#                 drift_by_columns = result.get('drift_by_columns', {})
#                 for feature, drift_info in drift_by_columns.items():
#                     is_drifted = drift_info.get('drift_detected', False)
#                     score = drift_info.get('drift_score', 0)
                    
#                     drift_scores[feature] = score
                    
#                     if is_drifted:
#                         drifted_features.append(feature)
                    
#                     # Update Prometheus metrics
#                     FEATURE_DRIFT.labels(feature_name=feature).set(1 if is_drifted else 0)
        
#         # Update global metrics
#         DRIFT_DETECTED.set(1 if drift_detected else 0)
#         DRIFT_SCORE.set(drift_score if drift_detected else 0)
#         DRIFTED_FEATURES_COUNT.set(len(drifted_features))
        
#         # Save HTML report
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         report_filename = f"drift_report_{timestamp}.html"
#         report_path = REPORTS_DIR / report_filename
#         report.save_html(str(report_path))
        
#         logger.info(f"📊 Report saved: {report_filename}")
        
#         # Return summary
#         return {
#             "status": "success",
#             "timestamp": datetime.now().isoformat(),
#             "drift_detected": drift_detected,
#             "drift_score": drift_score if drift_detected else 0,
#             "drifted_features": drifted_features,
#             "drift_scores": drift_scores,
#             "total_features": len(feature_cols),
#             "drifted_count": len(drifted_features),
#             "report_url": f"/reports/{report_filename}",
#             "report_filename": report_filename,
#             "reference_samples": len(ref_df),
#             "current_samples": len(curr_df)
#         }
    
#     except Exception as e:
#         logger.error(f"Error in drift analysis: {e}", exc_info=True)
#         raise

# # ============================================
# # STARTUP
# # ============================================

# @app.on_event("startup")
# async def startup_event():
#     """Startup tasks"""
#     logger.info("="*50)
#     logger.info("🚀 Starting Evidently AI Service")
#     logger.info("="*50)
    
#     if data_store.reference_data is not None:
#         logger.info(f"✅ Reference data loaded: {len(data_store.reference_data)} samples")
#         logger.info(f"   Features: {list(data_store.reference_data.columns)}")
#     else:
#         logger.warning("⚠️  No reference data loaded. Please upload reference data.")
    
#     logger.info(f"📁 Reports directory: {REPORTS_DIR}")
#     logger.info(f"📁 Data directory: {DATA_DIR}")
#     logger.info(f"📁 Reference directory: {REFERENCE_DIR}")
#     logger.info("="*50)
#     logger.info("✅ Service ready!")
#     logger.info("="*50)

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(
#         "main:app",
#         host="0.0.0.0",
#         port=8001,
#         reload=False,
#         log_level="info"
#     )


"""
============================================
EVIDENTLY AI - DRIFT DETECTION SERVICE
============================================

Main endpoints:
- POST   /capture
- POST   /capture/batch
- POST   /analyze
- POST   /reference
- GET    /health
- GET    /metrics
- GET    /reports/{name}
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import pandas as pd
import logging
import json

# Evidently
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset

# Prometheus
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# ============================================
# CONFIG
# ============================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("evidently")

BASE_DIR = Path("/app")
REPORTS_DIR = BASE_DIR / "reports"
DATA_DIR = BASE_DIR / "data"
REFERENCE_DIR = BASE_DIR / "reference"

for d in [REPORTS_DIR, DATA_DIR, REFERENCE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================
# PROMETHEUS METRICS
# ============================================

DRIFT_DETECTED = Gauge(
    "evidently_data_drift_detected",
    "1 if dataset drift detected"
)

DRIFT_SCORE = Gauge(
    "evidently_drift_score",
    "Share of drifted columns"
)

FEATURE_DRIFT = Gauge(
    "evidently_feature_drift",
    "Feature drift detected",
    ["feature_name"]
)

DRIFTED_FEATURES_COUNT = Gauge(
    "evidently_drifted_features_count",
    "Number of drifted features"
)

ANALYSIS_COUNT = Counter(
    "evidently_analysis_total",
    "Total drift analyses"
)

ANALYSIS_DURATION = Histogram(
    "evidently_analysis_duration_seconds",
    "Drift analysis duration"
)

# ============================================
# DATA MODELS (BACKWARD FRIENDLY)
# ============================================

class PredictionData(BaseModel):
    """
    Compatible with old service + MLflow
    """
    features: Dict[str, float]
    prediction: Optional[float] = None           # old
    prediction_proba: Optional[float] = None     # new
    prediction_label: Optional[int] = None       # new

    timestamp: Optional[str] = None
    model_version: Optional[str] = None          # MLflow model version
    run_id: Optional[str] = None                 # MLflow run_id


class BatchPredictionData(BaseModel):
    data: List[Dict[str, Any]]


class DriftAnalysisRequest(BaseModel):
    window_size: int = Field(500)
    threshold: float = Field(0.2)


class ReferenceDataRequest(BaseModel):
    data: List[Dict[str, Any]]
    description: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    reference_loaded: bool
    production_samples: int
    last_analysis: Optional[str]

# ============================================
# DATA STORE
# ============================================

class DataStore:
    def __init__(self):
        self.reference_data: Optional[pd.DataFrame] = None
        self.production_data: List[Dict] = []
        self.last_analysis_time: Optional[datetime] = None
        self.metadata: Dict[str, Any] = {}
        self._load_reference()

    def _load_reference(self):
        ref = REFERENCE_DIR / "reference_data.csv"
        meta = REFERENCE_DIR / "metadata.json"
        if ref.exists():
            self.reference_data = pd.read_csv(ref)
            logger.info(f"Loaded reference data: {len(self.reference_data)} rows")
        if meta.exists():
            self.metadata = json.loads(meta.read_text())

    def save_reference(self, df: pd.DataFrame, meta: Dict[str, Any]):
        df.to_csv(REFERENCE_DIR / "reference_data.csv", index=False)
        (REFERENCE_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
        self.reference_data = df
        self.metadata = meta

    def add_production(self, record: Dict[str, Any]):
        self.production_data.append(record)
        self.production_data = self.production_data[-10000:]

    def get_production_df(self, window: int):
        if not self.production_data:
            return pd.DataFrame()
        return pd.DataFrame(self.production_data[-window:])

    def clear_production(self):
        self.production_data = []


data_store = DataStore()

# ============================================
# FASTAPI
# ============================================

app = FastAPI(
    title="Evidently Drift Service",
    version="2.0.0"
)

# ---------- Health ----------

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy",
        reference_loaded=data_store.reference_data is not None,
        production_samples=len(data_store.production_data),
        last_analysis=data_store.last_analysis_time.isoformat() if data_store.last_analysis_time else None
    )

# ---------- Capture ----------

@app.post("/capture")
def capture(data: PredictionData):
    ts = data.timestamp or datetime.utcnow().isoformat()

    record = {
        **data.features,
        "prediction": data.prediction,
        "prediction_proba": data.prediction_proba,
        "prediction_label": data.prediction_label,
        "timestamp": ts,
        "model_version": data.model_version,
        "run_id": data.run_id,
    }

    data_store.add_production(record)
    return {"status": "ok", "samples": len(data_store.production_data)}


@app.post("/capture/batch")
def capture_batch(batch: BatchPredictionData):
    for item in batch.data:
        data_store.add_production(item)
    return {"status": "ok", "samples": len(data_store.production_data)}

# ---------- Reference ----------

@app.post("/reference")
def upload_reference(req: ReferenceDataRequest):
    df = pd.DataFrame(req.data)
    if df.empty:
        raise HTTPException(400, "Empty reference data")

    meta = {
        "description": req.description or "Reference dataset",
        "uploaded_at": datetime.utcnow().isoformat(),
        "samples": len(df),
        "features": list(df.columns)
    }

    data_store.save_reference(df, meta)
    return {"status": "ok", "samples": len(df)}

# ---------- Analyze ----------

EXCLUDE_COLS = {
    "prediction",
    "prediction_proba",
    "prediction_label",
    "timestamp",
    "model_version",
    "run_id",
    "Class",
}

@app.post("/analyze")
def analyze(req: DriftAnalysisRequest):
    if data_store.reference_data is None:
        raise HTTPException(400, "Reference data not loaded")

    prod_df = data_store.get_production_df(req.window_size)
    if prod_df.empty:
        raise HTTPException(400, "No production data")

    start = datetime.utcnow()
    result = perform_drift_analysis(data_store.reference_data, prod_df)

    ANALYSIS_COUNT.inc()
    ANALYSIS_DURATION.observe((datetime.utcnow() - start).total_seconds())
    data_store.last_analysis_time = datetime.utcnow()

    return result

# ---------- Reports ----------

@app.get("/reports/{name}", response_class=HTMLResponse)
def get_report(name: str):
    path = REPORTS_DIR / name
    if not path.exists():
        raise HTTPException(404, "Report not found")
    return path.read_text()

# ---------- Metrics ----------

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# ============================================
# DRIFT LOGIC
# ============================================

def perform_drift_analysis(ref: pd.DataFrame, cur: pd.DataFrame):
    common = set(ref.columns) & set(cur.columns)
    features = [c for c in common if c not in EXCLUDE_COLS]

    ref_df = ref[features]
    cur_df = cur[features]

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)
    data = report.as_dict()

    drifted = []
    detected = False
    drift_score = 0.0

    for m in data.get("metrics", []):
        if m.get("metric") == "DatasetDriftMetric":
            r = m.get("result", {})
            detected = r.get("dataset_drift", False)
            drift_score = r.get("share_of_drifted_columns", 0.0)

            for f, info in r.get("drift_by_columns", {}).items():
                FEATURE_DRIFT.labels(f).set(1 if info.get("drift_detected") else 0)
                if info.get("drift_detected"):
                    drifted.append(f)

    DRIFT_DETECTED.set(1 if detected else 0)
    DRIFT_SCORE.set(drift_score)
    DRIFTED_FEATURES_COUNT.set(len(drifted))

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    fname = f"drift_report_{ts}.html"
    report.save_html(str(REPORTS_DIR / fname))

    return {
        "status": "success",
        "drift_detected": detected,
        "drift_score": drift_score,
        "drifted_features": drifted,
        "report": f"/reports/{fname}"
    }
