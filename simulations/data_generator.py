"""
============================================
DATA GENERATOR
============================================

Generate realistic credit card fraud data with configurable drift
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import yaml
from pathlib import Path


class CreditCardDataGenerator:
    """Generate credit card fraud prediction data"""

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize data generator with config"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.features = list(self.config['features'].keys())
        
        # Remove target 'Class' from feature list
        if 'Class' in self.features:
            self.features.remove('Class')

        # Default fraud rate
        self.fraud_rate = self.config.get('defaults', {}).get('fraud_rate', 0.002)

    def generate_normal_sample(self) -> Dict[str, float]:
        """Generate a single normal sample"""
        sample = {}
        for feature in self.features:
            if feature.startswith('V'):
                # PCA-transformed features: standard normal
                sample[feature] = float(np.random.normal(0, 1))
            elif feature == 'Amount':
                # Transaction amount: lognormal distribution
                sample[feature] = float(np.random.lognormal(mean=3, sigma=1))
        # Target
        sample['Class'] = 1 if np.random.rand() < self.fraud_rate else 0
        return sample

    def generate_drifted_sample(
        self,
        drift_multiplier: float = 1.5,
        affected_features: Optional[List[str]] = None,
        noise_level: float = 0.2
    ) -> Dict[str, float]:
        """Generate a drifted sample"""
        sample = self.generate_normal_sample()

        # Determine which features to drift
        if affected_features is None:
            n_drift = np.random.randint(2, max(3, len(self.features)//3))
            affected_features = np.random.choice(
                self.features,
                size=n_drift,
                replace=False
            ).tolist()

        # Apply drift
        for feature in affected_features:
            if feature in sample:
                value = sample[feature]
                noise = np.random.normal(0, abs(value)*noise_level)
                sample[feature] = float(value * drift_multiplier + noise)

        return sample

    def generate_batch(
        self,
        n_samples: int = 100,
        scenario: str = "normal"
    ) -> List[Dict[str, float]]:
        """Generate batch of samples"""
        scenario_config = self.config['scenarios'].get(
            scenario,
            self.config['scenarios']['normal']
        )

        samples = []
        drift_multiplier = scenario_config.get('drift_multiplier', 1.0)
        noise_level = scenario_config.get('noise_level', 0.0)
        n_affected = scenario_config.get('affected_features', 3)

        for _ in range(n_samples):
            if scenario == "normal":
                sample = self.generate_normal_sample()
            else:
                affected = np.random.choice(
                    self.features,
                    size=min(n_affected, len(self.features)),
                    replace=False
                ).tolist()
                sample = self.generate_drifted_sample(
                    drift_multiplier=drift_multiplier,
                    affected_features=affected,
                    noise_level=noise_level
                )
            samples.append(sample)
        return samples

    def generate_dataframe(
        self,
        n_samples: int = 100,
        scenario: str = "normal"
    ) -> pd.DataFrame:
        """Generate DataFrame of samples"""
        return pd.DataFrame(self.generate_batch(n_samples, scenario))

    def get_feature_names(self) -> List[str]:
        """Get list of feature names"""
        return self.features.copy()


if __name__ == "__main__":
    print("Testing Credit Card Data Generator...")

    gen = CreditCardDataGenerator()

    print(f"\nFeatures: {gen.get_feature_names()}")

    # Generate normal sample
    print("\nNormal Sample:")
    sample = gen.generate_normal_sample()
    for k, v in sample.items():
        print(f"  {k}: {v:.3f}")

    # Generate drifted sample
    print("\nDrifted Sample (severe):")
    drifted = gen.generate_drifted_sample(drift_multiplier=2.0)
    for k, v in drifted.items():
        print(f"  {k}: {v:.3f}")

    # Generate batch
    print("\nGenerating batch...")
    df = gen.generate_dataframe(n_samples=10, scenario="moderate_drift")
    print(df.describe())
