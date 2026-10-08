"""
Shared feature scaler for the Isolation Forest and Autoencoder.

The scaler is fitted once using ONLY benign training traffic.
The fitted scaler is then reused for benign validation/test traffic
and all attack traffic so both models receive identical feature
preprocessing.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


def fit_and_save_scaler(
    X_train: pd.DataFrame,
    save_path: Path,
) -> StandardScaler:
    """Fit StandardScaler on benign training data and save it."""

    scaler = StandardScaler()
    scaler.fit(X_train)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, save_path)

    print(
        f"Fitted scaler on {len(X_train)} benign training rows, "
        f"saved to {save_path}"
    )

    return scaler


def load_scaler(path: Path) -> StandardScaler:
    """Load an existing fitted scaler."""

    if not path.exists():
        raise FileNotFoundError(
            f"No fitted scaler found at {path}. "
            "Run the Isolation Forest script first so the shared "
            "scaler is fitted and saved."
        )

    return joblib.load(path)
