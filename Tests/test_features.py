
import pandas as pd
import pytest

from Src.features import create_features


def test_create_features():
    """Test that engineered features are calculated correctly."""

    data = pd.DataFrame([
        {
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 45.0,
        }
    ])

    result = create_features(data)

    assert result["Diff temperature"].iloc[0] == 10.0
    assert result["Power"].iloc[0] == 67500.0


def test_create_features_does_not_modify_original_data():
    """Test that feature engineering preserves the original DataFrame."""

    data = pd.DataFrame([
        {
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 45.0,
        }
    ])

    original_columns = list(data.columns)

    create_features(data)

    assert list(data.columns) == original_columns


def test_create_features_rejects_missing_columns():
    """Test that missing required columns raise an error."""

    data = pd.DataFrame([
        {
            "Air temperature [K]": 300.0,
            "Torque [Nm]": 45.0,
        }
    ])

    with pytest.raises(ValueError, match="Missing required columns"):
        create_features(data)
