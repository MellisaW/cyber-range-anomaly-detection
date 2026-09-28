#!/usr/bin/env python3

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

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

    benign_train_path = (
        project_root / "data" / "processed"
        / "benign_phase3_zeek_features.csv"
    )

    benign_test_path = (
        project_root / "data" / "processed"
        / "benign_zeek_features.csv"
    )

    recon_path = (
        project_root / "data" / "processed"
        / "reconnaissance_zeek_features.csv"
    )

    model_path = (
        project_root / "models" / "isolation_forest"
        / "isolation_forest_model.joblib"
    )

    results_path = (
        project_root / "data" / "processed"
        / "isolation_forest_phase3_results.csv"
    )

    print("Loading datasets...")

    benign_train = load_features(benign_train_path)
    benign_test = load_features(benign_test_path)
    reconnaissance = load_features(recon_path)

    X_train = benign_train[FEATURE_COLUMNS]
    X_benign_test = benign_test[FEATURE_COLUMNS]
    X_recon = reconnaissance[FEATURE_COLUMNS]

    validation_path = (
        project_root / "data" / "processed"
        / "benign_phase3_validation_zeek_features.csv"
    )

    benign_validation = load_features(validation_path)
    X_validation = benign_validation[FEATURE_COLUMNS]

    print(f"Benign validation records: {len(X_validation)}")

    print(f"Benign training records: {len(X_train)}")
    print(f"Benign test records:     {len(X_benign_test)}")
    print(f"Reconnaissance records:  {len(X_recon)}")

    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train)

    # sklearn decision_function:
    # higher = more normal
    # lower = more anomalous
    train_scores = model.decision_function(X_train)

    benign_test_scores = model.decision_function(X_benign_test)
    recon_scores = model.decision_function(X_recon)

    # Initial threshold:
    # bottom 5% of benign training scores are treated as anomalous.

    validation_path = (
        project_root / "data" / "processed"
        / "benign_phase3_validation_zeek_features.csv"
    )

    benign_validation = load_features(validation_path)
    X_validation = benign_validation[FEATURE_COLUMNS]

    validation_scores = model.decision_function(X_validation)

    # Calibrate the anomaly threshold using fresh benign validation traffic.
    threshold = pd.Series(validation_scores).quantile(0.05)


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
    print(f"Threshold:       {threshold:.6f}")
    print(f"True positives:  {true_positives}")
    print(f"False negatives: {false_negatives}")
    print(f"False positives: {false_positives}")
    print(f"True negatives:  {true_negatives}")
    print(f"Detection rate:  {detection_rate:.4f}")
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

    print(f"\nSaved model to:   {model_path}")
    print(f"Saved results to: {results_path}")


if __name__ == "__main__":
    main()
