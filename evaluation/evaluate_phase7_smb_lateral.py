from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

INPUT = Path("data/processed/phase7_smb_lateral/smb_fresh_combined_features.csv")
OUTPUT = Path("data/processed/phase7_smb_lateral/smb_lateral_predictions.csv")

IF_PATH = Path("models/isolation_forest/isolation_forest_model.joblib")
SCALER_PATH = Path("models/common/scaler.joblib")
AE_PATH = Path("models/autoencoder/autoencoder_model.keras")

# Load frozen artifacts only. No fitting or retraining.
if_artifact = joblib.load(IF_PATH)
if_model = if_artifact["model"]
if_threshold = float(if_artifact["threshold"])
feature_columns = list(if_artifact["feature_columns"])

scaler = joblib.load(SCALER_PATH)
ae_model = load_model(AE_PATH, compile=False)
ae_threshold = 0.03580568  # Frozen Phase 4 threshold

df = pd.read_csv(INPUT)

missing = [c for c in feature_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing required model features: {missing}")

if list(getattr(scaler, "feature_names_in_", [])) != feature_columns:
    raise ValueError("Scaler feature names/order do not match the IF artifact.")

if len(df) == 0:
    raise ValueError("Input feature file contains no rows.")

X = df[feature_columns].astype(float)
if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Input contains NaN or infinite feature values.")

X_scaled = scaler.transform(X)

# Isolation Forest: lower decision scores are more anomalous.
if_scores = if_model.decision_function(X_scaled)
if_pred = if_scores < if_threshold

# Autoencoder: per-row mean squared reconstruction error.
reconstructed = ae_model.predict(X_scaled, verbose=0)
ae_errors = np.mean(np.square(X_scaled - reconstructed), axis=1)
ae_pred = ae_errors > ae_threshold

results = pd.DataFrame({
    "label": df["label"].astype(str),
    "source": "phase7_smb_lateral",
    "destination_port": df["id.resp_p"].astype(int),
    "if_score": if_scores,
    "if_threshold": if_threshold,
    "if_pred": if_pred,
    "ae_error": ae_errors,
    "ae_threshold": ae_threshold,
    "ae_pred": ae_pred,
    "hybrid_and_pred": if_pred & ae_pred,
    "hybrid_or_pred": if_pred | ae_pred,
})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT, index=False)

print("Saved predictions:", OUTPUT)
print("Rows evaluated:", len(results))
print("\nFlag counts:")
for col in ["if_pred", "ae_pred", "hybrid_and_pred", "hybrid_or_pred"]:
    print(f"{col}: {int(results[col].sum())}/{len(results)}")

print("\nPrediction rates:")
for col in ["if_pred", "ae_pred", "hybrid_and_pred", "hybrid_or_pred"]:
    print(f"{col}: {results[col].mean() * 100:.2f}%")

print("\nFirst five prediction rows:")
print(results.head().to_string(index=False))
