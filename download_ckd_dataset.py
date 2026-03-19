from ucimlrepo import fetch_ucirepo
import pandas as pd
import os

# Fetch the Chronic Kidney Disease dataset (UCI ID = 336)
ckd = fetch_ucirepo(id=336)

# Combine features and target into one DataFrame
df = ckd.data.features
df['class'] = ckd.data.targets

# Save the dataset into a "datasets" folder
os.makedirs("datasets", exist_ok=True)
df.to_csv("datasets/chronic_kidney_disease.csv", index=False)

print("✅ Dataset saved to datasets/chronic_kidney_disease.csv")


