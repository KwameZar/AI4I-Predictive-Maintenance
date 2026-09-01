from pathlib import Path

import joblib
import pandas as pd


# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Path to the saved model
MODEL_PATH = PROJECT_ROOT / "Models" / "gradient_boosting_model.joblib"

# Load the trained model
model = joblib.load(MODEL_PATH)


def predict_machine_failure(machine_data):
    """
    Predict whether a machine will fail.

    Parameters
    ----------
    machine_data : dict
        Machine measurements.

    Returns
    -------
    prediction : int
        0 = No failure
        1 = Machine failure

    probability : float
        Probability of machine failure.
    """

    # Convert input dictionary into a DataFrame
    data = pd.DataFrame([machine_data])

    # Make prediction
    prediction = model.predict(data)[0]

    # Get probability of failure
    probability = model.predict_proba(data)[0][1]

    return prediction, probability