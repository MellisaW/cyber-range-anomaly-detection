#!/usr/bin/env python3

from pathlib import Path
import pandas as pd


def main():
    project_root = Path(__file__).resolve().parents[2]

    data_dir = project_root / "data" / "processed"
    if_results_path = data_dir / "isolation_forest_phase4_results.csv"
    ae_results_path = data_dir / "autoencoder_phase4_results.csv"
    hybrid_results_path = data_dir / "hybrid_phase4_results.csv"

    print("Loading Isolation Forest and Autoencoder evaluation results...")

    df_if = pd.read_csv(if_results_path)
    df_ae = pd.read_csv(ae_results_path)

    required_if = {"label", "source", "anomaly_score", "predicted_anomaly"}
    required_ae = {"label", "source", "reconstruction_error", "predicted_anomaly"}

    if not required_if.issubset(df_if.columns):
        raise ValueError("Isolation Forest results are missing required columns.")

    if not required_ae.issubset(df_ae.columns):
        raise ValueError("Autoencoder results are missing required columns.")

    if len(df_if) != len(df_ae):
        raise ValueError(
            f"Result row counts differ: IF={len(df_if)}, AE={len(df_ae)}"
        )

    # Validate that row-by-row fusion is safe.
    for column in ("label", "source"):
        if not df_if[column].equals(df_ae[column]):
            raise ValueError(
                f"IF and AE results do not match in row order for '{column}'."
            )

    df = pd.DataFrame({
        "source": df_if["source"],
        "label": df_if["label"],
        "if_score": df_if["anomaly_score"],
        "if_pred": df_if["predicted_anomaly"].astype(bool),
        "ae_error": df_ae["reconstruction_error"],
        "ae_pred": df_ae["predicted_anomaly"].astype(bool),
    })

    print(f"Validated evaluation records: {len(df)}")

    df["or_pred"] = df["if_pred"] | df["ae_pred"]
    df["and_pred"] = df["if_pred"] & df["ae_pred"]

    strategies = [
        ("Isolation Forest Only", "if_pred"),
        ("Autoencoder Only", "ae_pred"),
        ("Hybrid OR-Gate (IF | AE)", "or_pred"),
        ("Hybrid AND-Gate (IF & AE)", "and_pred"),
    ]

    print("\n================ HYBRID FUSION RESULTS ================")

    for strategy, column in strategies:
        benign = df["source"] == "held_out_benign"
        attack = df["source"] == "reconnaissance"

        if not benign.any() or not attack.any():
            raise ValueError("Expected both held-out benign and reconnaissance records.")

        fp = int(df.loc[benign, column].sum())
        tn = int((~df.loc[benign, column]).sum())
        tp = int(df.loc[attack, column].sum())
        fn = int((~df.loc[attack, column]).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )
        fpr = fp / (fp + tn) if fp + tn else 0

        print(f"\n--- {strategy} ---")
        print(f"True Positives:       {tp}")
        print(f"True Negatives:       {tn}")
        print(f"False Positives:      {fp}")
        print(f"False Negatives:      {fn}")
        print(f"Precision:            {precision:.4%}")
        print(f"Recall / Detection:   {recall:.4%}")
        print(f"F1-score:             {f1:.4f}")
        print(f"False-positive rate:  {fpr:.4%}")

    df.to_csv(hybrid_results_path, index=False)
    print(f"\nSaved hybrid results to: {hybrid_results_path}")


if __name__ == "__main__":
    main()
