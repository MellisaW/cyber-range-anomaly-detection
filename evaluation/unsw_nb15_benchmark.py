from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE = Path("data/external/unsw-nb15")
OUT = Path("data/processed/unsw_nb15")
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = BASE / "UNSW_NB15_training-set.csv"
TEST_FILE = BASE / "UNSW_NB15_testing-set.csv"

RANDOM_STATE = 42
CALIBRATION_PERCENTILE = 99.0

CATEGORICAL_FEATURES = ["proto", "service", "state"]
EXCLUDED_FEATURES = {"id", "attack_cat", "label"}


def load_dataset(path):
    df = pd.read_csv(path)

    X = df.drop(columns=list(EXCLUDED_FEATURES)).copy()
    y = df["label"].astype(int)

    numeric_features = [
        col for col in X.columns
        if col not in CATEGORICAL_FEATURES
    ]

    # Explicit feature lists avoid pandas string-dtype inference issues.
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].fillna("missing").astype(str)

    X[numeric_features] = X[numeric_features].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(X[numeric_features].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite numeric values found in {path}")

    return df, X, y, numeric_features


def main():
    print("Loading UNSW-NB15 datasets...")
    train_df, X_all, y_all, numeric_features = load_dataset(TRAIN_FILE)
    test_df, X_test, y_test, _ = load_dataset(TEST_FILE)

    categorical_features = CATEGORICAL_FEATURES

    # Only normal records are used to fit the anomaly detector.
    normal_indices = np.flatnonzero(y_all.to_numpy() == 0)

    fit_indices, calibration_indices = train_test_split(
        normal_indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    X_fit = X_all.iloc[fit_indices]
    X_calibration = X_all.iloc[calibration_indices]

    print(f"Training normal records: {len(X_fit):,}")
    print(f"Calibration normal records: {len(X_calibration):,}")
    print(f"Test records: {len(X_test):,}")
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")

    # Fit all preprocessing using model-training normal records only.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ],
        remainder="drop",
    )

    X_fit_transformed = preprocessor.fit_transform(X_fit)
    X_calibration_transformed = preprocessor.transform(X_calibration)

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_fit_transformed)

    # Higher scores mean more anomalous.
    calibration_scores = -model.decision_function(
        X_calibration_transformed
    )

    threshold = float(
        np.percentile(calibration_scores, CALIBRATION_PERCENTILE)
    )

    print(f"\nCalibration percentile: {CALIBRATION_PERCENTILE}")
    print(f"Frozen benchmark threshold: {threshold:.8f}")

    # Evaluate once on the supplied test split.
    X_test_transformed = preprocessor.transform(X_test)
    test_scores = -model.decision_function(X_test_transformed)
    y_pred = (test_scores > threshold).astype(int)
    y_true = y_test.to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    results = {
        "dataset": "UNSW-NB15",
        "method": "Isolation Forest; normal-only training",
        "random_state": RANDOM_STATE,
        "n_estimators": 200,
        "calibration_percentile": CALIBRATION_PERCENTILE,
        "threshold": threshold,
        "training_normal_records": int(len(fit_indices)),
        "calibration_normal_records": int(len(calibration_indices)),
        "test_records": int(len(y_true)),
        "test_normal_records": int((y_true == 0).sum()),
        "test_attack_records": int((y_true == 1).sum()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall_detection_rate": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fpr),
        "roc_auc": float(roc_auc_score(y_true, test_scores)),
        "average_precision": float(
            average_precision_score(y_true, test_scores)
        ),
    }

    # Preserve row identifiers and labels for traceability.
    predictions = pd.DataFrame({
        "id": test_df["id"],
        "label": y_true,
        "attack_cat": test_df["attack_cat"],
        "anomaly_score": test_scores,
        "predicted_label": y_pred,
    })

    predictions_path = OUT / "unsw_nb15_test_predictions.csv"
    metrics_path = OUT / "unsw_nb15_benchmark_metrics.json"

    predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== UNSW-NB15 TEST RESULTS =====")
    print(f"TN: {tn:,} | FP: {fp:,}")
    print(f"FN: {fn:,} | TP: {tp:,}")
    print(f"Accuracy:            {accuracy:.4f}")
    print(f"Precision:           {precision:.4f}")
    print(f"Recall / detection:  {recall:.4f}")
    print(f"F1-score:            {f1:.4f}")
    print(f"False-positive rate: {fpr:.4f}")
    print(f"ROC-AUC:             {results['roc_auc']:.4f}")
    print(f"Average precision:   {results['average_precision']:.4f}")
    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
