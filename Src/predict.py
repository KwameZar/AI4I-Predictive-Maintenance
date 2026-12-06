
from functools import lru_cache
from pathlib import Path
import json

import joblib
import pandas as pd

from Src.features import create_features


# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the saved model
MODEL_PATH = PROJECT_ROOT / "Models" / "gradient_boosting_model_v2.joblib"

# Locate the model threshold configuration
THRESHOLD_PATH = PROJECT_ROOT / "Reports" / "model_thresholds.json"


@lru_cache(maxsize=1)
def load_model():
    """
    Load the trained model once and reuse it.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_threshold():
    """
    Load the selected classification threshold.
    """
    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Threshold configuration not found: {THRESHOLD_PATH}"
        )

    with open(THRESHOLD_PATH, "r") as file:
        config = json.load(file)

    threshold = config["gradient_boosting"]["threshold"]

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    return float(threshold)


def predict_machine_failure(machine_data: dict):
    """
    Predict whether a machine will fail.

    Parameters
    ----------
    machine_data : dict
        Raw machine measurements.

    Returns
    -------
    prediction : int
        0 = No failure
        1 = Machine failure

    probability : float
        Probability of machine failure.
    """

    # Convert input into a DataFrame
    data = pd.DataFrame([machine_data])

    # Generate engineered features
    data = create_features(data)

    # Load model and selected threshold
    model = load_model()
    threshold = load_threshold()

    # Calculate probability of machine failure
    probability = float(model.predict_proba(data)[0][1])

    # Apply the validation-selected threshold
    prediction = int(probability >= threshold)

    return prediction, probability
