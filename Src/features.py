
import pandas as pd


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features for the AI4I predictive
    maintenance dataset.
    """

    required_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
    ]

    # Check for missing columns
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Create a copy to preserve the original data
    data = data.copy()

    # Calculate temperature difference
    data["Diff temperature"] = (
        data["Process temperature [K]"]
        - data["Air temperature [K]"]
    )

    # Calculate the existing model's speed-torque feature
    data["Power"] = (
        data["Rotational speed [rpm]"]
        * data["Torque [Nm]"]
    )

    return data
