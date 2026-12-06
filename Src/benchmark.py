
import time
import json
from pathlib import Path

import joblib
import pandas as pd

from Src.features import create_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "Models"
REPORT_DIR = PROJECT_ROOT / "Reports"


MODELS = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting_model_v2.joblib",
    "XGBoost": "xgboost.joblib",
}


SAMPLE_DATA = {
    "Type": "M",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 45.0,
    "Tool wear [min]": 120,
}


def benchmark_model(model, data, repetitions=1000):
    """
    Measure prediction latency for one record.
    """

    # Warm-up
    model.predict_proba(data)

    times = []

    for _ in range(repetitions):
        start = time.perf_counter()
        model.predict_proba(data)
        end = time.perf_counter()

        times.append((end - start) * 1000)

    sorted_times = sorted(times)

    return {
        "mean_latency_ms": sum(times) / len(times),
        "median_latency_ms": sorted_times[len(sorted_times) // 2],
        "min_latency_ms": min(times),
        "max_latency_ms": max(times),
    }


def benchmark_batch(model, data, batch_size=100, repetitions=100):
    """
    Measure batch prediction latency and throughput.
    """

    # Create a batch containing 100 records
    batch_data = pd.concat(
        [data] * batch_size,
        ignore_index=True
    )

    # Warm-up
    model.predict_proba(batch_data)

    times = []

    for _ in range(repetitions):
        start = time.perf_counter()
        model.predict_proba(batch_data)
        end = time.perf_counter()

        times.append(end - start)

    mean_latency_seconds = sum(times) / len(times)

    throughput = batch_size / mean_latency_seconds

    sorted_times = sorted(times)

    return {
        "batch_size": batch_size,
        "mean_batch_latency_ms": mean_latency_seconds * 1000,
        "median_batch_latency_ms": sorted_times[len(sorted_times) // 2] * 1000,
        "throughput_records_per_second": throughput,
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw_data = pd.DataFrame([SAMPLE_DATA])
    data = create_features(raw_data)

    results = {}

    for model_name, filename in MODELS.items():
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            print(f"Skipping {model_name}: model file not found")
            continue

        print(f"\nBenchmarking {model_name}...")

        model = joblib.load(model_path)

        # Single-record benchmark
        single_metrics = benchmark_model(model, data)

        # Batch benchmark
        batch_metrics = benchmark_batch(
            model,
            data,
            batch_size=100,
            repetitions=100
        )

        results[model_name] = {
            "single_record": single_metrics,
            "batch_prediction": batch_metrics,
        }

        print("\nSingle-record prediction:")
        print(
            f"Mean latency: "
            f"{single_metrics['mean_latency_ms']:.4f} ms"
        )
        print(
            f"Median latency: "
            f"{single_metrics['median_latency_ms']:.4f} ms"
        )

        print("\nBatch prediction (100 records):")
        print(
            f"Mean batch latency: "
            f"{batch_metrics['mean_batch_latency_ms']:.4f} ms"
        )
        print(
            f"Median batch latency: "
            f"{batch_metrics['median_batch_latency_ms']:.4f} ms"
        )
        print(
            f"Throughput: "
            f"{batch_metrics['throughput_records_per_second']:.2f} "
            f"records/second"
        )

    report_path = REPORT_DIR / "benchmark_results.json"

    with open(report_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nBenchmark report saved to: {report_path}")


if __name__ == "__main__":
    main()
