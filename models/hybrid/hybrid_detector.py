#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

def main():
    project_root = Path(__file__).resolve().parents[2]

    if_results_path = project_root / "data" / "processed" / "isolation_forest_phase4_results.csv"
    ae_results_path = project_root / "data" / "processed" / "autoencoder_phase4_results.csv"
    hybrid_results_path = project_root / "data" / "processed" / "hybrid_phase4_results.csv"

    print("Loading Isolation Forest and Autoencoder phase 4 evaluation results...")

    df_if = pd.read_csv(if_results_path)
    df_ae = pd.read_csv(ae_results_path)

    # Merge results on index/source/label
    df = pd.DataFrame({
        "source": df_if["source"],
        "label": df_if["label"],
        "if_score": df_if["anomaly_score"],
        "if_pred": df_if["predicted_anomaly"],
        "ae_error": df_ae["reconstruction_error"],
        "ae_pred": df_ae["predicted_anomaly"],
    })

    print(f"Total merged evaluation records: {len(df)}")

    # Strategy 1: Logical OR Fusion
    df["or_pred"] = df["if_pred"] | df["ae_pred"]

    # Strategy 2: Logical AND Fusion
    df["and_pred"] = df["if_pred"] & df["ae_pred"]

    print("\n================ HYBRID FUSION RESULTS ================")

    for strategy, col in [("Isolation Forest Only", "if_pred"),
                         ("Autoencoder Only", "ae_pred"),
                         ("Hybrid OR-Gate (IF | AE)", "or_pred"),
                         ("Hybrid AND-Gate (IF & AE)", "and_pred")]:

        benign_mask = df["source"] == "held_out_benign"
        recon_mask = df["source"] == "reconnaissance"

        fp = df[benign_mask][col].sum()
        tn = (~df[benign_mask][col]).sum()

        tp = df[recon_mask][col].sum()
        fn = (~df[recon_mask][col]).sum()

#        fpr = fp / len(df[benign_mask]) if len(df[benign_mask]) else 0
#        dr = tp / len(df[recon_mask]) if len(df[recon_mask]) else 0

#        print(f"\n--- {strategy} ---")
#        print(f"True Positives:      {tp:4d} / {len(df[recon_mask])}")
#        print(f"False Positives:     {fp:4d} / {len(df[benign_mask])}")
#        print(f"Detection Rate (DR): {dr:.4%}")
#        print(f"False Alarm Rate (FPR): {fpr:.4%}")
#


        fpr = fp / len(df[benign_mask]) if len(df[benign_mask]) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0
        )

        # In this binary evaluation, Detection Rate is equivalent to Recall.
        dr = recall

        print(f"\n--- {strategy} ---")
        print(f"True Positives:      {tp:4d}")
        print(f"True Negatives:      {tn:4d}")
        print(f"False Positives:     {fp:4d}")
        print(f"False Negatives:     {fn:4d}")
        print(f"Precision:            {precision:.4%}")
        print(f"Recall:               {recall:.4%}")
        print(f"F1-score:             {f1:.4f}")
        print(f"Detection Rate (DR):  {dr:.4%}")
        print(f"False Alarm Rate (FPR): {fpr:.4%}")




    df.to_csv(hybrid_results_path, index=False)
    print(f"\nSaved hybrid fusion evaluation results to: {hybrid_results_path}")

if __name__ == "__main__":
    main()
