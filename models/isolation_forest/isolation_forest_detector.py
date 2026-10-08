#!/usr/bin/env python3

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

from models.common.scaling import fit_and_save_scaler


FEATURE_COLUMNS = [
    "duration",
    "orig_bytes",
    "resp_bytes",
    "orig_pkts",
    "resp_pkts",
    "orig_ip_bytes",
    "resp_ip_bytes",
    "id.resp_p",
    "ip_proto",
    "total_bytes",
    "total_pkts",
    "bytes_per_packet",
    "packets_per_second",
    "distinct_dst_ports_5s",
]


def load_features(path):
    df = pd.read_csv(path)

    missing = [column for column in FEATURE_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError(f"Missing feature values found in {path}")

    return df


def main():
    project_root = Path(__file__).resolve().parents[2]

    benign_path = (
        project_root / "data" / "processed"
        / "benign_diverse_zeek_features.csv"
    )

    recon_path = (
        project_root / "data" / "processed"
        / "reconnaissance_zeek_features_v2.csv"
    )

    model_path = (
        project_root / "models" / "isolation_forest"
        / "isolation_forest_model.joblib"
    )

    scaler_path = (
        project_root / "models" / "common"
        / "scaler.joblib"
    )

    results_path = (
        project_root / "data" / "processed"
        / "isolation_forest_phase4_results.csv"
    )

    print("Loading datasets...")

    benign = load_features(benign_path)
    reconnaissance = load_features(recon_path)

    # Preserve chronological order from the captured traffic.
    benign = benign.reset_index(drop=True)

    # Deterministic chronological split:
    # 60% training, 20% validation, 20% held-out test.
    n = len(benign)

    train_end = int(n * 0.60)
    validation_end = int(n * 0.80)

    benign_train = benign.iloc[:train_end].copy()
    benign_validation = benign.iloc[train_end:validation_end].copy()
    benign_test = benign.iloc[validation_end:].copy()

    X_train = benign_train[FEATURE_COLUMNS]
    X_validation = benign_validation[FEATURE_COLUMNS]
    X_benign_test = benign_test[FEATURE_COLUMNS]
    X_recon = reconnaissance[FEATURE_COLUMNS]

    print(f"Benign total:       {len(benign)}")
    print(f"Benign training:    {len(X_train)}")
    print(f"Benign validation:  {len(X_validation)}")
    print(f"Benign test:        {len(X_benign_test)}")
    print(f"Reconnaissance:     {len(X_recon)}")

    print("\nFitting shared scaler on benign training data...")

    scaler = fit_and_save_scaler(
        X_train,
        scaler_path,
    )

    X_train_scaled = scaler.transform(X_train)
    X_validation_scaled = scaler.transform(X_validation)
    X_benign_test_scaled = scaler.transform(X_benign_test)
    X_recon_scaled = scaler.transform(X_recon)

    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train_scaled)

    # sklearn decision_function:
    # higher = more normal
    # lower = more anomalous.

    validation_scores = model.decision_function(X_validation_scaled)
    benign_test_scores = model.decision_function(X_benign_test_scaled)
    recon_scores = model.decision_function(X_recon_scaled)

    # Calibrate threshold using fresh benign validation traffic.
    threshold = pd.Series(validation_scores).quantile(0.15)

    benign_predictions = benign_test_scores < threshold
    recon_predictions = recon_scores < threshold

    false_positives = int(benign_predictions.sum())
    true_negatives = int((~benign_predictions).sum())

    true_positives = int(recon_predictions.sum())
    false_negatives = int((~recon_predictions).sum())

    false_positive_rate = (
        false_positives / len(benign_test_scores)
        if len(benign_test_scores)
        else 0
    )

    detection_rate = (
        true_positives / len(recon_scores)
        if len(recon_scores)
        else 0
    )

    print("\n=== Isolation Forest Results ===")
    print(f"Threshold:           {threshold:.6f}")
    print(f"True positives:      {true_positives}")
    print(f"False negatives:     {false_negatives}")
    print(f"False positives:     {false_positives}")
    print(f"True negatives:      {true_negatives}")
    print(f"Detection rate:      {detection_rate:.4f}")
    print(f"False-positive rate: {false_positive_rate:.4f}")

    results = pd.concat(
        [
            pd.DataFrame(
                {
                    "label": "benign",
                    "source": "held_out_benign",
                    "anomaly_score": benign_test_scores,
                    "predicted_anomaly": benign_predictions,
                }
            ),
            pd.DataFrame(
                {
                    "label": "reconnaissance",
                    "source": "reconnaissance",
                    "anomaly_score": recon_scores,
                    "predicted_anomaly": recon_predictions,
                }
            ),
        ],
        ignore_index=True,
    )

    results.to_csv(results_path, index=False)

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "threshold": threshold,
        },
        model_path,
    )

    print(f"\nSaved scaler to:  {scaler_path}")
    print(f"Saved model to:   {model_path}")
    print(f"Saved results to: {results_path}")


if __name__ == "__main__":
    main()
