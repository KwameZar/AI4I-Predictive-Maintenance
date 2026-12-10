
import json

from Src import drift_monitoring_report


def test_drift_report_is_generated(tmp_path, monkeypatch):
    """
    Test that the drift monitoring report is created
    successfully as a JSON file.
    """

    report_path = tmp_path / "drift_monitoring_report.json"

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_PATH",
        report_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_reference_data",
        lambda: list(range(10000)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_current_data",
        lambda: list(range(1)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_feature_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "monitor_psi_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_categorical_drift",
        lambda reference, current: None,
    )

    drift_monitoring_report.generate_drift_report()

    assert report_path.exists()


def test_drift_report_contains_correct_summary(tmp_path, monkeypatch):
    """
    Test that the report contains the correct
    monitoring summary information.
    """

    report_path = tmp_path / "drift_monitoring_report.json"

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_PATH",
        report_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_reference_data",
        lambda: list(range(10000)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_current_data",
        lambda: list(range(1)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_feature_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "monitor_psi_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_categorical_drift",
        lambda reference, current: None,
    )

    drift_monitoring_report.generate_drift_report()

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    summary = report["monitoring_summary"]

    assert summary["reference_observations"] == 10000
    assert summary["current_observations"] == 1
    assert summary["minimum_required_observations"] == 100
    assert summary["significance_level"] == 0.05
    assert summary["drift_checks_evaluated"] is False


def test_unperformed_drift_checks_are_saved_as_null(tmp_path, monkeypatch):
    """
    Test that unperformed drift checks are represented
    as null in the JSON report.
    """

    report_path = tmp_path / "drift_monitoring_report.json"

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_PATH",
        report_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_reference_data",
        lambda: list(range(10000)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_current_data",
        lambda: list(range(1)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_feature_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "monitor_psi_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_categorical_drift",
        lambda reference, current: None,
    )

    drift_monitoring_report.generate_drift_report()

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    assert report["numerical_drift_ks_test"] is None
    assert report["numerical_drift_psi"] is None
    assert report["categorical_drift_chi_square"] is None


def test_drift_report_is_valid_json(tmp_path, monkeypatch):
    """
    Test that the generated report can be read
    and parsed as valid JSON.
    """

    report_path = tmp_path / "drift_monitoring_report.json"

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_PATH",
        report_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "REPORT_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_reference_data",
        lambda: list(range(10000)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "load_current_data",
        lambda: list(range(1)),
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_feature_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "monitor_psi_drift",
        lambda reference, current: None,
    )

    monkeypatch.setattr(
        drift_monitoring_report,
        "detect_categorical_drift",
        lambda reference, current: None,
    )

    drift_monitoring_report.generate_drift_report()

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    assert isinstance(report, dict)
    assert "report_generated_at" in report
    assert "monitoring_summary" in report
