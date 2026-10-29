#!/usr/bin/env python3
"""
Score any scenario feature CSV with the FROZEN detectors. Nothing is retrained
or re-tuned.

Usage (from the project root):
    python evaluation/score_scenario.py <features.csv> <source_name> [--benign]

    <features.csv>  output of features/scripts/zeek_conn_to_features.py
    <source_name>   short scenario name written to the 'source' column
    --benign        the file is known benign traffic: the flag rate is then a
                    false-positive rate. Without it, every row is treated as
                    attack traffic and the flag rate is recall, so only use it
                    for captures where every flow is genuinely malicious.

Writes data/processed/scenarios/<source_name>_predictions.csv, which has the same
columns as the Phase 6/7 prediction files.

Frozen artifacts used:
  models/common/scaler.joblib
  models/isolation_forest/isolation_forest_model.joblib  (holds its threshold)
  models/autoencoder/autoencoder_model.keras
The autoencoder threshold is not stored in the model file, so it is recomputed
exactly as autoencoder_detector.py does it (85th percentile of the benign
validation-split errors) and checked against the published value 0.035806.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from models.common.scaling import load_scaler

PUBLISHED_AE_THRESHOLD = 0.035806

FEATURES = [
    "duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
    "orig_ip_bytes", "resp_ip_bytes", "id.resp_p", "ip_proto", "total_bytes",
    "total_pkts", "bytes_per_packet", "packets_per_second",
    "distinct_dst_ports_5s",
]


def recon_error(model, X):
    return np.mean(np.square(X - model.predict(X, verbose=0)), axis=1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    is_benign = "--benign" in sys.argv
    if len(args) != 2:
        print(__doc__)
        sys.exit(1)
    features_path, source = Path(args[0]), args[1]

    df = pd.read_csv(features_path)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"Missing feature columns: {missing}")
    if df[FEATURES].isna().any().any():
        sys.exit("NaN values in feature columns")

    scaler = load_scaler(PROJECT_ROOT / "models/common/scaler.joblib")
    if_art = joblib.load(PROJECT_ROOT / "models/isolation_forest/isolation_forest_model.joblib")
    ae = keras.models.load_model(PROJECT_ROOT / "models/autoencoder/autoencoder_model.keras")

    # Recompute the AE threshold exactly as the training script did.
    benign = pd.read_csv(PROJECT_ROOT / "data/processed/benign_diverse_zeek_features.csv")
    n = len(benign)
    val = benign.iloc[int(n * 0.60):int(n * 0.80)][FEATURES]
    ae_threshold = float(pd.Series(recon_error(ae, scaler.transform(val))).quantile(0.85))
    drift = abs(ae_threshold - PUBLISHED_AE_THRESHOLD)
    print(f"AE threshold recomputed: {ae_threshold:.6f} (published {PUBLISHED_AE_THRESHOLD})")
    if drift > 5e-4:
        print("WARNING: recomputed AE threshold differs from the published value. "
              "Do not report these results until this is resolved.")

    if_threshold = float(if_art["threshold"])
    if list(if_art["feature_columns"]) != FEATURES:
        sys.exit("IF feature_columns do not match this script")

    X = scaler.transform(df[FEATURES])
    if_score = if_art["model"].decision_function(X)
    ae_err = recon_error(ae, X)

    out = pd.DataFrame({
        "label": df["label"] if "label" in df.columns else source,
        "source": source,
        "if_score": if_score, "if_threshold": if_threshold,
        "if_pred": if_score < if_threshold,
        "ae_error": ae_err, "ae_threshold": ae_threshold,
        "ae_pred": ae_err > ae_threshold,
    })
    out["hybrid_and_pred"] = out["if_pred"] & out["ae_pred"]
    out["hybrid_or_pred"] = out["if_pred"] | out["ae_pred"]
    out["destination_port"] = df["id.resp_p"].astype(int).values

    out_dir = PROJECT_ROOT / "data/processed/scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source}_predictions.csv"
    out.to_csv(out_path, index=False)

    kind = "false-positive rate" if is_benign else "recall (all rows assumed attack)"
    print(f"\n{source}: {len(out)} records, flag rate = {kind}")
    for col, name in [("if_pred", "Isolation Forest"), ("ae_pred", "Autoencoder"),
                      ("hybrid_and_pred", "Hybrid AND"), ("hybrid_or_pred", "Hybrid OR")]:
        print(f"  {name:17s} {int(out[col].sum()):5d} / {len(out)}  ({out[col].mean():.2%})")
    print("\nBy destination port:")
    print(out.groupby("destination_port")[["if_pred", "ae_pred", "hybrid_and_pred"]]
          .agg(["sum"]).assign(n=out.groupby("destination_port").size()).to_string())
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
