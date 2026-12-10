
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REFERENCE_DATA_PATH = (
    PROJECT_ROOT / "Data" / "Raw" / "ai4i2020.csv"
)

# Use the same configurable database path as monitoring.py.
# This supports both local development and Docker deployment.
MONITORING_DB_PATH = Path(
    os.getenv(
        "MONITORING_DB_PATH",
        str(PROJECT_ROOT / "monitoring.db")
    )
)


# ============================================================
# FEATURES TO MONITOR
# ============================================================

NUMERICAL_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_FEATURES = [
    "Type",
]


# ============================================================
# DRIFT DETECTION CONFIGURATION
# ============================================================

MINIMUM_OBSERVATIONS = 100
SIGNIFICANCE_LEVEL = 0.05
PSI_NUMBER_OF_BINS = 10
MINIMUM_EXPECTED_FREQUENCY = 5


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

def load_reference_data():
    """
    Load the original AI4I dataset used for model development.
    """

    data = pd.read_csv(REFERENCE_DATA_PATH)

    return data


# ============================================================
# LOAD CURRENT MONITORING DATA
# ============================================================

def load_current_data():
    """
    Load machine measurements recorded by the prediction API.
    """

    connection = sqlite3.connect(MONITORING_DB_PATH)

    try:
        data = pd.read_sql_query(
            """
            SELECT
                machine_type AS Type,
                air_temperature AS "Air temperature [K]",
                process_temperature AS "Process temperature [K]",
                rotational_speed AS "Rotational speed [rpm]",
                torque AS "Torque [Nm]",
                tool_wear AS "Tool wear [min]"
            FROM predictions
            """,
            connection,
        )

    finally:
        connection.close()

    return data


# ============================================================
# COMPARE FEATURE STATISTICS
# ============================================================

def compare_feature_statistics(reference_data, current_data):
    """
    Compare summary statistics of reference and current data.
    """

    if current_data.empty:
        print("No current monitoring data available.")
        return

    print("\n========== FEATURE STATISTICS COMPARISON ==========")

    for feature in NUMERICAL_FEATURES:

        reference_mean = reference_data[feature].mean()
        current_mean = current_data[feature].mean()

        reference_std = reference_data[feature].std()
        current_std = current_data[feature].std()

        print(f"\nFeature: {feature}")

        print(f"Reference mean: {reference_mean:.3f}")
        print(f"Current mean: {current_mean:.3f}")

        print(f"Reference standard deviation: {reference_std:.3f}")
        print(f"Current standard deviation: {current_std:.3f}")

    print("\n===================================================")


# ============================================================
# POPULATION STABILITY INDEX (PSI)
# ============================================================

def calculate_psi(reference_values, current_values, number_of_bins=10):
    """
    Calculate the Population Stability Index (PSI)
    between reference and current numerical data.

    Bin boundaries are determined using reference-data quantiles.
    """

    reference_values = pd.Series(reference_values).dropna()
    current_values = pd.Series(current_values).dropna()

    if reference_values.empty or current_values.empty:
        raise ValueError(
            "Reference and current data must contain observations."
        )

    quantiles = np.linspace(0, 1, number_of_bins + 1)

    bin_edges = np.unique(
        np.quantile(reference_values, quantiles)
    )

    if len(bin_edges) < 2:
        raise ValueError(
            "Cannot calculate PSI because the reference "
            "feature has insufficient variation."
        )

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    reference_bins = pd.cut(
        reference_values,
        bins=bin_edges,
        include_lowest=True,
    )

    current_bins = pd.cut(
        current_values,
        bins=bin_edges,
        include_lowest=True,
    )

    reference_proportions = (
        reference_bins.value_counts(normalize=True, sort=False)
    )

    current_proportions = (
        current_bins.value_counts(normalize=True, sort=False)
    )

    epsilon = 1e-6

    reference_proportions = reference_proportions.clip(
        lower=epsilon
    )

    current_proportions = current_proportions.clip(
        lower=epsilon
    )

    psi = np.sum(
        (current_proportions - reference_proportions)
        * np.log(current_proportions / reference_proportions)
    )

    return float(psi)


# ============================================================
# NUMERICAL DRIFT DETECTION USING KS TEST
# ============================================================

def detect_feature_drift(reference_data, current_data):
    """
    Detect numerical feature drift using the
    Kolmogorov-Smirnov two-sample test.
    """

    print("\n========== STATISTICAL DRIFT DETECTION ==========")

    if len(current_data) < MINIMUM_OBSERVATIONS:

        print(
            f"Insufficient monitoring observations: "
            f"{len(current_data)}"
        )

        print(
            f"At least {MINIMUM_OBSERVATIONS} observations "
            f"are required."
        )

        print("Statistical drift testing skipped.")

        return None

    results = []

    for feature in NUMERICAL_FEATURES:

        reference_values = reference_data[feature].dropna()
        current_values = current_data[feature].dropna()

        if reference_values.empty or current_values.empty:
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values,
        )

        drift_detected = bool(
            p_value < SIGNIFICANCE_LEVEL
        )

        result = {
            "feature": feature,
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": drift_detected,
        }

        results.append(result)

        status = (
            "DRIFT DETECTED"
            if drift_detected
            else "NO DRIFT DETECTED"
        )

        print(f"\nFeature: {feature}")
        print(f"KS statistic: {statistic:.4f}")
        print(f"P-value: {p_value:.6f}")
        print(f"Result: {status}")

    drifted_features = sum(
        result["drift_detected"]
        for result in results
    )

    print("\n========== DRIFT SUMMARY ==========")

    print(f"Features tested: {len(results)}")
    print(f"Features with drift signals: {drifted_features}")

    print("===================================")

    return results


# ============================================================
# NUMERICAL DRIFT MONITORING USING PSI
# ============================================================

def monitor_psi_drift(reference_data, current_data):
    """
    Calculate PSI for all monitored numerical features.
    """

    print("\n========== PSI DRIFT MONITORING ==========")

    if len(current_data) < MINIMUM_OBSERVATIONS:

        print(
            f"Insufficient monitoring observations: "
            f"{len(current_data)}"
        )

        print(
            f"At least {MINIMUM_OBSERVATIONS} observations "
            f"are required."
        )

        print("PSI calculation skipped.")

        return None

    results = []

    for feature in NUMERICAL_FEATURES:

        psi_value = calculate_psi(
            reference_data[feature],
            current_data[feature],
            number_of_bins=PSI_NUMBER_OF_BINS,
        )

        if psi_value < 0.10:
            status = "LITTLE DISTRIBUTION CHANGE"

        elif psi_value < 0.25:
            status = "MODERATE DISTRIBUTION CHANGE"

        else:
            status = "SIGNIFICANT DISTRIBUTION CHANGE"

        result = {
            "feature": feature,
            "psi": psi_value,
            "status": status,
        }

        results.append(result)

        print(f"\nFeature: {feature}")
        print(f"PSI: {psi_value:.4f}")
        print(f"Result: {status}")

    print("\n==========================================")

    return results


# ============================================================
# CATEGORICAL DRIFT DETECTION USING CHI-SQUARE TEST
# ============================================================

def detect_categorical_drift(reference_data, current_data):
    """
    Detect categorical feature drift using the
    Chi-square test of homogeneity.

    Checks expected category frequencies before
    interpreting the Chi-square test.
    """

    print("\n========== CATEGORICAL DRIFT DETECTION ==========")

    if len(current_data) < MINIMUM_OBSERVATIONS:

        print(
            f"Insufficient monitoring observations: "
            f"{len(current_data)}"
        )

        print(
            f"At least {MINIMUM_OBSERVATIONS} observations "
            f"are required."
        )

        print("Categorical drift testing skipped.")

        return None

    results = []

    for feature in CATEGORICAL_FEATURES:

        reference_values = reference_data[feature].dropna()
        current_values = current_data[feature].dropna()

        if reference_values.empty or current_values.empty:

            print(f"\nFeature: {feature}")
            print("Missing category observations. Test skipped.")

            continue

        reference_counts = reference_values.value_counts()
        current_counts = current_values.value_counts()

        categories = sorted(
            set(reference_counts.index)
            | set(current_counts.index)
        )

        if len(categories) < 2:

            print(f"\nFeature: {feature}")
            print("Fewer than two categories found. Test skipped.")

            continue

        contingency_table = pd.DataFrame(
            {
                "Reference": reference_counts.reindex(
                    categories,
                    fill_value=0,
                ),
                "Current": current_counts.reindex(
                    categories,
                    fill_value=0,
                ),
            }
        )

        statistic, p_value, degrees_of_freedom, expected = (
            chi2_contingency(contingency_table)
        )

        minimum_expected_frequency = float(expected.min())

        if minimum_expected_frequency < MINIMUM_EXPECTED_FREQUENCY:

            print(f"\nFeature: {feature}")

            print(
                "Chi-square test result not interpreted because "
                "some expected frequencies are below "
                f"{MINIMUM_EXPECTED_FREQUENCY}."
            )

            print(
                "Minimum expected frequency: "
                f"{minimum_expected_frequency:.2f}"
            )

            continue

        drift_detected = bool(
            p_value < SIGNIFICANCE_LEVEL
        )

        result = {
            "feature": feature,
            "chi2_statistic": float(statistic),
            "p_value": float(p_value),
            "degrees_of_freedom": int(degrees_of_freedom),
            "minimum_expected_frequency": minimum_expected_frequency,
            "drift_detected": drift_detected,
        }

        results.append(result)

        status = (
            "DRIFT DETECTED"
            if drift_detected
            else "NO DRIFT DETECTED"
        )

        print(f"\nFeature: {feature}")
        print("Category proportions:")

        print(
            contingency_table.div(
                contingency_table.sum(axis=0),
                axis=1,
            ).round(4)
        )

        print(
            f"Minimum expected frequency: "
            f"{minimum_expected_frequency:.2f}"
        )

        print(f"Chi-square statistic: {statistic:.4f}")
        print(f"P-value: {p_value:.6f}")
        print(f"Degrees of freedom: {degrees_of_freedom}")
        print(f"Result: {status}")

    print("\n===============================================")

    return results


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    reference_data = load_reference_data()
    current_data = load_current_data()

    print("Reference data shape:", reference_data.shape)
    print("Current monitoring data shape:", current_data.shape)

    compare_feature_statistics(
        reference_data,
        current_data,
    )

    detect_feature_drift(
        reference_data,
        current_data,
    )

    monitor_psi_drift(
        reference_data,
        current_data,
    )

    detect_categorical_drift(
        reference_data,
        current_data,
    )
