
import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Use the environment variable if provided.
# Otherwise, use monitoring.db in the project root.
MONITORING_DB_PATH = Path(
    os.getenv(
        "MONITORING_DB_PATH",
        str(PROJECT_ROOT / "monitoring.db")
    )
)


# ============================================================
# INITIALIZE MONITORING DATABASE
# ============================================================

def initialize_monitoring_db():
    """
    Create the prediction monitoring database and table
    if they do not already exist.
    """

    # Ensure the database directory exists
    MONITORING_DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(MONITORING_DB_PATH)

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                machine_type TEXT NOT NULL,
                air_temperature REAL NOT NULL,
                process_temperature REAL NOT NULL,
                rotational_speed REAL NOT NULL,
                torque REAL NOT NULL,
                tool_wear REAL NOT NULL,
                prediction INTEGER NOT NULL,
                failure_probability REAL NOT NULL,
                threshold REAL NOT NULL
            )
            """
        )

        connection.commit()

    finally:
        connection.close()


# ============================================================
# LOG PREDICTIONS
# ============================================================

def log_prediction(
    machine_data: dict,
    prediction: int,
    probability: float,
    threshold: float,
):
    """
    Save one prediction and its input features to SQLite.
    """

    timestamp = datetime.now(timezone.utc).isoformat()

    connection = sqlite3.connect(MONITORING_DB_PATH)

    try:
        connection.execute(
            """
            INSERT INTO predictions (
                timestamp,
                machine_type,
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,
                prediction,
                failure_probability,
                threshold
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                machine_data["Type"],
                machine_data["Air temperature [K]"],
                machine_data["Process temperature [K]"],
                machine_data["Rotational speed [rpm]"],
                machine_data["Torque [Nm]"],
                machine_data["Tool wear [min]"],
                prediction,
                probability,
                threshold,
            ),
        )

        connection.commit()

    finally:
        connection.close()


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    initialize_monitoring_db()

    print(
        f"Monitoring database initialized: "
        f"{MONITORING_DB_PATH}"
    )
