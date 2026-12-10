
import json
from datetime import datetime, timezone
from pathlib import Path

from Src.drift_monitoring import (
    load_reference_data,
    load_current_data,
    detect_feature_drift,
    monitor_psi_drift,
    detect_categorical_drift,
    MINIMUM_OBSERVATIONS,
    SIGNIFICANCE_LEVEL,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = PROJECT_ROOT / "Reports"

REPORT_PATH = REPORT_DIR / "drift_monitoring_report.json"


# ============================================================
# GENERATE DRIFT MONITORING REPORT
# ============================================================

def generate_drift_report():
    """
    Run drift detection and save the results as a JSON report.
    """

    # Load reference and current monitoring data
    reference_data = load_reference_data()
    current_data = load_current_data()

    print("\nGenerating drift monitoring report...")

    print(f"Reference observations: {len(reference_data)}")
    print(f"Current observations: {len(current_data)}")

    # Run numerical KS drift detection
    numerical_drift_results = detect_feature_drift(
        reference_data,
        current_data,
    )

    # Run numerical PSI monitoring
    psi_results = monitor_psi_drift(
        reference_data,
        current_data,
    )

    # Run categorical Chi-square drift detection
    categorical_drift_results = detect_categorical_drift(
        reference_data,
        current_data,
    )

    # Build report
    report = {
        "report_generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "monitoring_summary": {
            "reference_observations": len(reference_data),
            "current_observations": len(current_data),
            "minimum_required_observations": MINIMUM_OBSERVATIONS,
            "significance_level": SIGNIFICANCE_LEVEL,
            "drift_checks_evaluated": (
                len(current_data) >= MINIMUM_OBSERVATIONS
            ),
        },

        "numerical_drift_ks_test": numerical_drift_results,

        "numerical_drift_psi": psi_results,

        "categorical_drift_chi_square": categorical_drift_results,
    }

    # Create Reports folder if it does not exist
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save report as JSON
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nDrift monitoring report saved successfully.")
    print(f"Report location: {REPORT_PATH}")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    generate_drift_report()
