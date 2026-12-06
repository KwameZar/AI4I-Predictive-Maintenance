
import pandas as pd

from Src.drift_monitoring import (
    load_reference_data,
    detect_feature_drift,
    calculate_psi,
    detect_categorical_drift,
    NUMERICAL_FEATURES,
)


def test_drift_detector_with_similar_data():
    """
    Test that the KS detector runs successfully
    when current data comes from the reference dataset.
    """

    reference_data = load_reference_data()

    current_data = reference_data.sample(
        n=500,
        random_state=42,
    ).copy()

    results = detect_feature_drift(
        reference_data,
        current_data,
    )

    assert results is not None
    assert len(results) == len(NUMERICAL_FEATURES)


def test_drift_detector_with_shifted_data():
    """
    Test whether the KS detector identifies
    deliberately shifted numerical distributions.
    """

    reference_data = load_reference_data()

    current_data = reference_data.sample(
        n=500,
        random_state=42,
    ).copy()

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
    similar reference and current distributions.
    """

    reference_data = load_reference_data()

    current_data = reference_data.sample(
        n=500,
        random_state=42,
    ).copy()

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

    reference_data = load_reference_data()

    current_data = reference_data.sample(
        n=500,
        random_state=42,
    ).copy()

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
    report drift when both datasets have identical
    machine-type proportions.
    """

    reference_data = load_reference_data()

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

    reference_data = load_reference_data()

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
