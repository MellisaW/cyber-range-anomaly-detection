#!/usr/bin/env python3

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/port_scan_01_zeek/port_scan_01_features.csv"
OUTPUT = ROOT / "data/processed/port_scan_01_predictions.csv"

IF_PATH = ROOT / "models/isolation_forest/isolation_forest_model.joblib"
SCALER_PATH = ROOT / "models/common/scaler.joblib"
AE_PATH = ROOT / "models/autoencoder/autoencoder_model.keras"

# Existing Autoencoder threshold previously recorded for this project.
AE_THRESHOLD = 0.03580568

def main():
    print("Loading captured port-scan features...")
    df = pd.read_csv(INPUT)

    artifact = joblib.load(IF_PATH)
    if_model = artifact["model"]
    if_features = artifact["feature_columns"]
    if_threshold = float(artifact["threshold"])

    scaler = joblib.load(SCALER_PATH)
    ae_model = tf.keras.models.load_model(AE_PATH, compile=False)

    # Use the Isolation Forest's saved feature order for both models.
    features = list(if_features)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = df[features].apply(pd.to_numeric, errors="raise")

    if X.isna().any().any() or not np.isfinite(X.to_numpy()).all():
        raise ValueError("Input contains missing or non-finite feature values.")

    if hasattr(scaler, "feature_names_in_"):
        scaler_features = list(scaler.feature_names_in_)
        if scaler_features != features:
            raise ValueError(
                "Feature-order mismatch between saved scaler and IF artifact.\n"
                f"IF: {features}\nScaler: {scaler_features}"
            )

    X_scaled = scaler.transform(X)

    if_model_scores = if_model.decision_function(X_scaled)
    if_predictions = if_model_scores < if_threshold

    if ae_model.input_shape[-1] != X_scaled.shape[1]:
        raise ValueError(
            f"Autoencoder expects {ae_model.input_shape[-1]} features, "
            f"but the prepared input has {X_scaled.shape[1]}."
        )

    reconstructed = ae_model.predict(X_scaled, verbose=0)
    ae_errors = np.mean(np.square(X_scaled - reconstructed), axis=1)
    ae_predictions = ae_errors > AE_THRESHOLD

    # Primary project fusion strategy: both models must flag the record.
    and_predictions = if_predictions & ae_predictions
    or_predictions = if_predictions | ae_predictions

    results = df.copy()
    results["if_score"] = if_model_scores
    results["if_pred"] = if_predictions.astype(int)
    results["ae_error"] = ae_errors
    results["ae_pred"] = ae_predictions.astype(int)
    results["hybrid_and_pred"] = and_predictions.astype(int)
    results["hybrid_or_pred"] = or_predictions.astype(int)

    results.to_csv(OUTPUT, index=False)

    total = len(results)
    print("\n========== PORT-SCAN SCORING RESULTS ==========")
    print(f"Input records:       {total}")
    print(f"IF threshold:        {if_threshold:.8f}")
    print(f"AE threshold:        {AE_THRESHOLD:.8f}")
    print(f"IF flagged:          {int(if_predictions.sum())}/{total}")
    print(f"AE flagged:          {int(ae_predictions.sum())}/{total}")
    print(f"Hybrid AND flagged:  {int(and_predictions.sum())}/{total}")
    print(f"Hybrid OR flagged:   {int(or_predictions.sum())}/{total}")
    print(f"Saved predictions:   {OUTPUT.relative_to(ROOT)}")

    print("\nFirst 10 predictions:")
    print(results[
        ["id.resp_p", "if_score", "if_pred", "ae_error",
         "ae_pred", "hybrid_and_pred"]
    ].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
