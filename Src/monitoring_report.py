
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONITORING_DB_PATH = PROJECT_ROOT / "monitoring.db"


def load_predictions():
    """
    Load all recorded predictions from the monitoring database.
    """

    connection = sqlite3.connect(MONITORING_DB_PATH)

    try:
        data = pd.read_sql_query(
            "SELECT * FROM predictions",
            connection,
        )
    finally:
        connection.close()

    return data


def generate_prediction_report():
    """
    Generate summary statistics for recorded predictions.
    """

    data = load_predictions()

    if data.empty:
        print("No prediction records found.")
        return

    total_predictions = len(data)

    failure_predictions = int(
        (data["prediction"] == 1).sum()
    )

    normal_predictions = int(
        (data["prediction"] == 0).sum()
    )

    failure_prediction_rate = (
        failure_predictions / total_predictions
    ) * 100

    average_failure_probability = (
        data["failure_probability"].mean()
    ) * 100

    print("\n========== PREDICTION MONITORING REPORT ==========")

    print(f"Total predictions: {total_predictions}")
    print(f"Predicted failures: {failure_predictions}")
    print(f"Predicted normal operations: {normal_predictions}")

    print(
        f"Failure prediction rate: "
        f"{failure_prediction_rate:.2f}%"
    )

    print(
        f"Average failure probability: "
        f"{average_failure_probability:.4f}%"
    )

    print("\nPrediction distribution:")
    print(data["prediction"].value_counts().sort_index())

    print("\n==================================================")


if __name__ == "__main__":
    generate_prediction_report()
