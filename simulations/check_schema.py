import pandas as pd

ref = pd.read_csv("../mlflow_data/reference/reference_processed.csv")
print("\n📌 Reference schema:")
print(ref.dtypes)
print(ref.head(3))

from simulator import PredictionSimulator
sim = PredictionSimulator("config.yaml")
sample = sim.generate_sample(scenario="normal")
print("\n📌 Sample inference schema:")
print({k: type(v).__name__ for k,v in sample.items()})
