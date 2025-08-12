

import pandas as pd
import json
import pickle
from sklearn.ensemble import HistGradientBoostingRegressor


OUTPUT_DIR = "assets"
DATASET_PATH = r"K:\Datasets (Misc)\iot_telemetry_data.csv"
df = pd.read_csv(DATASET_PATH)

# Preserve ts, humidity, light, and temp
df = df.dropna(subset=["temp", "humidity", "light"]).copy()
df = df.sort_values("ts").reset_index(drop=True)

# Cast booleans to ints (scikit-learn tree models accept 0/1 fine)
if df["light"].dtype == bool or df["light"].dropna().isin([True, False]).all():
    df["light"] = df["light"].astype(int)

# Build lagged temperature feature: temp[t-1]
df["temp_lag1"] = df["temp"].shift(1)
# Drop first row with NaN lag
df = df.dropna(subset=["temp_lag1"]).reset_index(drop=True)

# exogenous features
FEATURES = ["temp_lag1", "humidity", "light"]
TARGET = "temp"
X = df[FEATURES]
y = df[TARGET]

# Fit a strong nonlinear regressor
model = HistGradientBoostingRegressor(
    learning_rate=0.05,
    max_depth=8,
    max_bins=255,
    l2_regularization=0.0,
    early_stopping=False, # no validation set so fit on all data unconditionally
    random_state=42
)
model.fit(X, y)

# Save model and metadata
feature_means = X.mean().to_dict()   # used to seed data generator with a realistic scale
feature_means["light"] = int(df["light"].mode()[0])  # use mode for light (if boolean, it will be 0 or 1)
print("feature means:", feature_means)
meta = {
    "features": FEATURES,
    "target": TARGET,
    "feature_means": feature_means,
    "notes": "Model predicts temp[t] from [temp[t-1], humidity[t], light[t]]."
}

# Persist model + simple metadata (important for feature order)
with open(f"{OUTPUT_DIR}/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open(f"{OUTPUT_DIR}/model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("Saved model.pkl and model_meta.json")