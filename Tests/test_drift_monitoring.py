
import numpy as np
import pandas as pd

from Src.drift_monitoring import (
    detect_feature_drift,
    calculate_psi,
    detect_categorical_drift,
    NUMERICAL_FEATURES,
)


def make_reference_data(n=1000):
    """
    Create a deterministic synthetic reference dataset.

    This avoids depending on the original AI4I CSV file,
    which is intentionally excluded from GitHub.
    """

    rng = np.random.default_rng(42)

    data = pd.DataFrame({
        "Air temperature [K]": rng.normal(300, 2, n),
        "Process temperature [K]": rng.normal(310, 2, n),
        "Rotational speed [rpm]": rng.normal(1500, 100, n),
        "Torque [Nm]": rng.normal(40, 8, n),
        "Tool wear [min]": rng.uniform(0, 250, n),
        "Type": rng.choice(
            ["L", "M", "H"],
            size=n,
            p=[0.6, 0.3, 0.1],
        ),
    })

    return data


def test_drift_detector_with_similar_data():
    """
    Test that the KS detector does not identify drift
    when reference and current data are identical.
    """

    reference_data = make_reference_data()

    current_data = reference_data.copy()

    results = detect_feature_drift(
        reference_data,
        current_data,
    )

    assert results is not None
    assert len(results) == len(NUMERICAL_FEATURES)

    assert all(
        not result["drift_detected"]
        for result in results
    )


def test_drift_detector_with_shifted_data():
    """
    Test whether the KS detector identifies
    deliberately shifted numerical distributions.
    """

    reference_data = make_reference_data()

    current_data = reference_data.copy()

    for feature in NUMERICAL_FEATURES:
        current_data[feature] = (
            current_data[feature] + 100
        )

    results = detect_feature_drift(
        reference_data,
        current_data,
    )

    assert results is not None

    assert all(
        result["drift_detected"]
        for result in results
    )


def test_psi_with_similar_data():
    """
    Test that PSI is low when comparing
    identical reference and current distributions.
    """

    reference_data = make_reference_data()

    current_data = reference_data.copy()

    for feature in NUMERICAL_FEATURES:

        psi_value = calculate_psi(
            reference_data[feature],
            current_data[feature],
        )

        assert psi_value >= 0
        assert psi_value < 0.10


def test_psi_with_shifted_data():
    """
    Test that PSI increases when the current
    distribution is deliberately shifted.
    """

    reference_data = make_reference_data()

    current_data = reference_data.copy()

    for feature in NUMERICAL_FEATURES:

        current_data[feature] = (
            current_data[feature] + 100
        )

        psi_value = calculate_psi(
            reference_data[feature],
            current_data[feature],
        )

        assert psi_value > 0.25


def test_categorical_drift_with_similar_data():
    """
    Test that the Chi-square detector does not
    report drift when category proportions are identical.
    """

    reference_data = make_reference_data()

    current_data = reference_data.copy()

    results = detect_categorical_drift(
        reference_data,
        current_data,
    )

    assert results is not None
    assert len(results) == 1

    assert results[0]["feature"] == "Type"
    assert not results[0]["drift_detected"]


def test_categorical_drift_with_shifted_data():
    """
    Test whether the Chi-square detector identifies
    a substantial change in machine-type proportions.
    """

    reference_data = make_reference_data()

    current_data = pd.DataFrame({
        "Type": (
            ["L"] * 50
            + ["M"] * 100
            + ["H"] * 350
        )
    })

    results = detect_categorical_drift(
        reference_data,
        current_data,
    )

    assert results is not None
    assert len(results) == 1

    assert results[0]["feature"] == "Type"
    assert results[0]["drift_detected"]


def test_categorical_drift_skips_when_expected_counts_are_too_small():
    """
    Test that categorical drift detection skips
    the Chi-square result when expected frequencies
    are below the configured minimum.
    """

    reference_data = pd.DataFrame({
        "Type": (
            ["L"] * 990
            + ["M"] * 9
            + ["H"] * 1
        )
    })

    current_data = pd.DataFrame({
        "Type": ["L"] * 100
    })

    results = detect_categorical_drift(
        reference_data,
        current_data,
    )

    assert results == []
