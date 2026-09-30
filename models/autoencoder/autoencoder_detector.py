#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from tensorflow import keras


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


def build_autoencoder(input_dim):
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(input_dim, activation="linear"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )

    return model


def reconstruction_errors(model, X):
    reconstructed = model.predict(X, verbose=0)
    errors = np.mean(np.square(X - reconstructed), axis=1)
    return errors


def main():
    project_root = Path(__file__).resolve().parents[2]

    benign_train_path = (
        project_root / "data" / "processed"
        / "benign_phase3_zeek_features.csv"
    )

    benign_validation_path = (
        project_root / "data" / "processed"
        / "benign_phase3_validation_zeek_features.csv"
    )

    benign_test_path = (
        project_root / "data" / "processed"
        / "benign_zeek_features.csv"
    )

    reconnaissance_path = (
        project_root / "data" / "processed"
        / "reconnaissance_zeek_features.csv"
    )

    model_path = (
        project_root / "models" / "autoencoder"
        / "autoencoder_model.keras"
    )

    scaler_path = (
        project_root / "models" / "autoencoder"
        / "autoencoder_scaler.joblib"
    )

    results_path = (
        project_root / "data" / "processed"
        / "autoencoder_phase4_results.csv"
    )

    print("Loading datasets...")

    benign_train = load_features(benign_train_path)
    benign_validation = load_features(benign_validation_path)
    benign_test = load_features(benign_test_path)
    reconnaissance = load_features(reconnaissance_path)

    print(f"Benign training records:     {len(benign_train)}")
    print(f"Benign validation records:   {len(benign_validation)}")
    print(f"Benign test records:         {len(benign_test)}")
    print(f"Reconnaissance records:      {len(reconnaissance)}")

    X_train = benign_train[FEATURE_COLUMNS]
    X_validation = benign_validation[FEATURE_COLUMNS]
    X_benign_test = benign_test[FEATURE_COLUMNS]
    X_recon = reconnaissance[FEATURE_COLUMNS]

    print("\nScaling features...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_validation_scaled = scaler.transform(X_validation)
    X_benign_test_scaled = scaler.transform(X_benign_test)
    X_recon_scaled = scaler.transform(X_recon)

    print("\nBuilding Autoencoder...")

    model = build_autoencoder(len(FEATURE_COLUMNS))

    model.summary()

    print("\nTraining Autoencoder...")

    model.fit(
        X_train_scaled,
        X_train_scaled,
        epochs=100,
        batch_size=8,
        validation_data=(X_validation_scaled, X_validation_scaled),
        shuffle=True,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
            )
        ],
    )

    print("Training complete.")

    validation_errors = reconstruction_errors(
        model,
        X_validation_scaled,
    )

    benign_test_errors = reconstruction_errors(
        model,
        X_benign_test_scaled,
    )

    recon_errors = reconstruction_errors(
        model,
        X_recon_scaled,
    )

    # Calibrate the threshold using fresh benign validation traffic.
    threshold = pd.Series(validation_errors).quantile(0.95)

    benign_predictions = benign_test_errors > threshold
    recon_predictions = recon_errors > threshold

    false_positives = int(benign_predictions.sum())
    true_negatives = int((~benign_predictions).sum())

    true_positives = int(recon_predictions.sum())
    false_negatives = int((~recon_predictions).sum())

    false_positive_rate = (
        false_positives / len(benign_test_errors)
        if len(benign_test_errors)
        else 0
    )

    detection_rate = (
        true_positives / len(recon_errors)
        if len(recon_errors)
        else 0
    )

    print("\n=== Autoencoder Results ===")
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
                    "reconstruction_error": benign_test_errors,
                    "predicted_anomaly": benign_predictions,
                }
            ),
            pd.DataFrame(
                {
                    "label": "reconnaissance",
                    "source": "reconnaissance",
                    "reconstruction_error": recon_errors,
                    "predicted_anomaly": recon_predictions,
                }
            ),
        ],
        ignore_index=True,
    )

    results.to_csv(results_path, index=False)

    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    print(f"\nSaved model to:   {model_path}")
    print(f"Saved scaler to:  {scaler_path}")
    print(f"Saved results to: {results_path}")


if __name__ == "__main__":
    main()
