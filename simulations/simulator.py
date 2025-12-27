"""
============================================
PREDICTION SIMULATOR
============================================

Simulate prediction requests to API and capture to Evidently
"""

import requests
import time
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
from tqdm import tqdm
from colorama import Fore, Style, init
import yaml
import logging
import uuid
import random
import pandas as pd

from data_generator import CreditCardDataGenerator  # Updated for creditcard dataset

# Initialize colorama
init(autoreset=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PredictionSimulator:
    """Simulate prediction traffic for Credit Card Fraud API"""

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize simulator"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.fraud_ratio = 0.0017  # 0.17%
        self.run_id = uuid.uuid4()
        self.api_config = self.config['api']
        self.data_generator = CreditCardDataGenerator(config_path)

        # Statistics
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'total_latency': 0.0,
            'predictions': [],
            'errors': []
        }

     # ✨ New: Generate one sample to match reference data format
    def generate_sample(self, scenario="normal"):
        ref = pd.read_csv("../mlflow_data/raw/creditcard.csv")
        stats = ref.describe()
        features = {
        f"V{i}": float(np.random.normal(stats.loc['mean', f"V{i}"], stats.loc['std', f"V{i}"]))
        for i in range(1, 29)
        }
        features["Amount"] = float(np.random.normal(stats.loc['mean', "Amount"], stats.loc['std', "Amount"]))
        features["Class"] = int(random.random() < 0.0017)  # 0.17%
        return features
    
    def generate_dataset(self, n_samples=100, scenario="normal"):
        df = self.generate_sample(n_samples, scenario)  # đã có sẵn
        df = self._inject_realistic_fraud_ratio(df)
        return df

    def _inject_realistic_fraud_ratio(self, df):
        """ Giữ đúng tỉ lệ fraud 0.17% sau khi tạo sample """
        total = len(df)
        n_fraud = int(total * self.fraud_ratio)
        
        # Reset tất cả về 0 (không fraud)
        df["Class"] = 0
        
        if n_fraud > 0:
            fraud_idxs = np.random.choice(df.index, n_fraud, replace=False)
            df.loc[fraud_idxs, "Class"] = 1

        return df

    def check_api_health(self) -> bool:
        """Check if API is healthy"""
        try:
            response = requests.get(self.api_config['health_url'], timeout=5)
            if response.status_code == 200:
                data = response.json()
                logger.info(f"✓ API is healthy: {data.get('status', 'unknown')}")
                logger.info(f"  Model: {data.get('model_name', 'N/A')} v{data.get('model_version', 'N/A')}")
                return True
            else:
                logger.error(f"✗ API returned status {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"✗ Cannot reach API: {e}")
            return False

    def send_prediction(
        self,
        features: Dict[str, float],
        capture_to_evidently: bool = True
    ) -> Optional[Dict]:
        """Send single prediction request"""
        try:
            # Chỉ gửi mảng features
            features_to_send = features.copy()
            features_to_send.pop('Class', None)
            payload = {
                "features": list(features_to_send.values())
            }
            # print(f"Sending to prediction: {payload}")

            # Gửi request và đo latency
            start_time = time.time()
            response = requests.post(
                self.api_config['prediction_url'],
                json=payload,
                timeout=10
            )
            # print(f"Response: {response.status_code}, {response.text}")
            latency = time.time() - start_time

            # Cập nhật stats
            self.stats['total_requests'] += 1
            self.stats['total_latency'] += latency

            if response.status_code == 200:
                result = response.json()
                self.stats['successful_requests'] += 1
                # Lưu xác suất để thống kê
                self.stats['predictions'].append(result['probability'])

                # Capture tới Evidently
                if capture_to_evidently:
                    self._capture_to_evidently(features, result)

                return {
                    'success': True,
                    'fraud': result['fraud'],
                    'probability': result['probability'],
                    'latency': latency,
                    'model_version': result.get('model_version', 'unknown')
                }
            else:
                self.stats['failed_requests'] += 1
                self.stats['errors'].append(response.text)
                return {
                    'success': False,
                    'error': response.text,
                    'status_code': response.status_code,
                    'latency': latency
                }

        except Exception as e:
            self.stats['failed_requests'] += 1
            self.stats['errors'].append(str(e))
            return {
                'success': False,
                'error': str(e),
                'latency': latency if 'latency' in locals() else None
            }

    def _capture_to_evidently(self, features: Dict[str, float], result: Dict):
        """
        Gửi dữ liệu prediction tới Evidently
        """
        payload = {
            "features": features,
            "prediction": int(result['fraud']),           # hoặc result['prediction'] nếu bạn có
            "prediction_proba": float(result['probability']),
            "prediction_label": int(result['fraud']),
            "timestamp": datetime.now().isoformat(),
            "model_version": self.config['model']['version'],
            "run_id": str(self.run_id)                          # run_id có thể tự tạo khi start simulation
        }
        # logger.info(f"Sending to Evidently: {payload}")
        try:
            response = requests.post(
                self.api_config['evidently_capture_url'],
                json=payload,
                timeout=2
            )
            # print(f"Evidently response: {response.status_code}, {response.text}")
        except Exception as e:
            print(f"Evidently capture failed: {e}")
            logger.debug(f"Evidently capture failed: {e}")

    def run_simulation(
        self,
        n_requests: int = 100,
        scenario: str = "normal",
        fraud_rate: float = None,
        requests_per_second: float = 2.0,
        capture_to_evidently: bool = True,
        show_progress: bool = True
    ) -> Dict:
        """Run simulation with specified parameters"""
        logger.info("="*60)
        logger.info(f"{Fore.CYAN}Starting Simulation{Style.RESET_ALL}")
        logger.info("="*60)
        logger.info(f"Scenario: {scenario}")
        logger.info(f"Requests: {n_requests}")
        logger.info(f"Rate: {requests_per_second} req/s")
        logger.info(f"Capture to Evidently: {capture_to_evidently}")
        logger.info("="*60)

        # Check API health
        if not self.check_api_health():
            logger.error("API is not healthy. Aborting simulation.")
            return self.stats

        # Set fraud rate if provided
        if fraud_rate is not None:
            self.data_generator.fraud_rate = fraud_rate

        delay = 1.0 / requests_per_second if requests_per_second > 0 else 0
        logger.info("Generating samples...")
        # samples = self.data_generator.generate_batch(n_requests, scenario)
        
        # Test by X_test real data
        df = pd.read_csv("../mlflow_data/processed/X_test.csv")
        # Drop "Amount_log" if exists 
        if "Amount_log" in df.columns:
            df = df.drop(columns=["Amount_log"])
        # Lấy 1000 mẫu đầu tiên để test
        df = df.head(1000)
        print(f"📌 Loaded X_test samples: {df.shape}")

        samples = df.to_dict(orient="records")

        iterator = tqdm(samples, desc=f"{Fore.CYAN}Sending predictions{Style.RESET_ALL}",
                        unit="req", ncols=100) if show_progress else samples

        for features in iterator:
            result = self.send_prediction(features, capture_to_evidently)
            if result and result['success'] and show_progress:
                avg_latency = self.stats['total_latency'] / self.stats['total_requests']
                if hasattr(iterator, 'set_postfix'):
                    iterator.set_postfix({'latency': f"{avg_latency:.3f}s", 'fraud': result['fraud']})
            if delay > 0:
                time.sleep(delay)

        self._print_summary()
        return self.stats

    def _print_summary(self):
        """Print simulation summary"""
        logger.info("\n" + "="*60)
        logger.info(f"{Fore.GREEN}Simulation Complete{Style.RESET_ALL}")
        logger.info("="*60)
        total = self.stats['total_requests']
        success = self.stats['successful_requests']
        failed = self.stats['failed_requests']
        logger.info(f"Total Requests:      {total}")
        logger.info(f"Successful:          {Fore.GREEN}{success}{Style.RESET_ALL}")
        logger.info(f"Failed:              {Fore.RED}{failed}{Style.RESET_ALL}")
        if total > 0:
            success_rate = (success / total) * 100
            logger.info(f"Success Rate:        {success_rate:.2f}%")
            if success > 0:
                avg_latency = self.stats['total_latency'] / success
                logger.info(f"Average Latency:     {avg_latency:.3f}s")
        if self.stats['predictions']:
            predictions = self.stats['predictions']
            logger.info(f"\nPrediction Statistics:")
            logger.info(f"  Mean:              {np.mean(predictions):.3f}")
            logger.info(f"  Std:               {np.std(predictions):.3f}")
            logger.info(f"  Min:               {np.min(predictions):.3f}")
            logger.info(f"  Max:               {np.max(predictions):.3f}")
        if self.stats['errors']:
            logger.warning(f"\n{Fore.YELLOW}Errors encountered: {len(self.stats['errors'])}{Style.RESET_ALL}")
            for i, error in enumerate(self.stats['errors'][:5]):
                logger.warning(f"  {i+1}. {error}")
        logger.info("="*60)

    def run_traffic_pattern(self, pattern: str = "steady", scenario: str = "normal",
                            fraud_rate: float = None, capture_to_evidently: bool = True) -> Dict:
        """Run simulation with predefined traffic pattern"""
        traffic_config = self.config['traffic'].get(pattern)
        if not traffic_config:
            logger.error(f"Unknown traffic pattern: {pattern}")
            return self.stats

        logger.info(f"Running traffic pattern: {pattern}")
        logger.info(f"Description: {traffic_config['description']}")

        if pattern == "gradual":
            start_rps = traffic_config['start_rps']
            end_rps = traffic_config['end_rps']
            duration = traffic_config['duration_seconds']
            steps = 10
            step_duration = duration / steps

            for i in range(steps):
                current_rps = start_rps + (end_rps - start_rps) * (i / steps)
                n_requests = int(current_rps * step_duration)
                logger.info(f"\nStep {i+1}/{steps}: {current_rps:.1f} req/s for {step_duration:.0f}s")
                self.run_simulation(n_requests=n_requests, scenario=scenario,
                                    fraud_rate=fraud_rate, requests_per_second=current_rps,
                                    capture_to_evidently=capture_to_evidently, show_progress=True)
        else:
            rps = traffic_config['requests_per_second']
            duration = traffic_config['duration_seconds']
            n_requests = int(rps * duration)
            self.run_simulation(n_requests=n_requests, scenario=scenario,
                                fraud_rate=fraud_rate, requests_per_second=rps,
                                capture_to_evidently=capture_to_evidently, show_progress=True)

        return self.stats

    def trigger_drift_analysis(self, window_size: int = 100) -> Optional[Dict]:
        """Trigger drift analysis in Evidently"""
        try:
            logger.info(f"\nTriggering drift analysis (window: {window_size})...")
            response = requests.post(self.api_config['evidently_analyze_url'],
                                     json={"window_size": window_size, "threshold": 0.1}, timeout=150)
            if response.status_code == 200:
                result = response.json()
                logger.info("Drift Analysis Results:")
                logger.info(f"  Drift Detected:      {result.get('drift_detected', False)}")
                logger.info(f"  Drift Score:         {result.get('drift_score', 0):.3f}")
                logger.info(f"  Drifted Features:    {result.get('drifted_count', 0)}")
                if result.get('drifted_features'):
                    logger.info(f"  Features: {', '.join(result['drifted_features'])}")
                logger.info(f"  Report: {result.get('report_filename', 'N/A')}")
                return result
            else:
                logger.error(f"Analysis failed: {response.text}")
                return None
        except Exception as e:
            logger.error(f"Failed to trigger analysis: {e}")
            return None

    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'total_latency': 0.0,
            'predictions': [],
            'errors': []
        }


if __name__ == "__main__":
    simulator = PredictionSimulator()
    simulator.run_simulation(n_requests=50, scenario="normal", fraud_rate=0.002, requests_per_second=5)
    simulator.trigger_drift_analysis(window_size=50)
