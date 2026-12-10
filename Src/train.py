
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier

from Src.features import create_features


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "Data" / "Raw" / "ai4i2020.csv"

MODEL_DIR = PROJECT_ROOT / "Models"

REPORT_DIR = PROJECT_ROOT / "Reports"

GRADIENT_BOOSTING_MODEL_PATH = (
    MODEL_DIR / "gradient_boosting_model_v2.joblib"
)

COMPARISON_REPORT_PATH = (
    REPORT_DIR / "model_comparison.json"
)

THRESHOLD_REPORT_PATH = (
    REPORT_DIR / "threshold_comparison.json"
)

# Threshold configuration used by the prediction pipeline
INFERENCE_THRESHOLD_PATH = (
    REPORT_DIR / "model_thresholds.json"
)

TARGET = "Machine failure"

RANDOM_STATE = 42

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.25

# Candidate probability thresholds to investigate
THRESHOLDS = np.arange(0.05, 0.96, 0.01)


# --------------------------------------------------
# 2. MLflow configuration
# --------------------------------------------------

MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment("AI4I Predictive Maintenance")


# --------------------------------------------------
# 3. Load and prepare data
# --------------------------------------------------

def load_data():
    """Load dataset and generate engineered features."""

    data = pd.read_csv(DATA_PATH)

    data = create_features(data)

    return data


# --------------------------------------------------
# 4. Prepare features and target
# --------------------------------------------------

def prepare_data(data):
    """Separate predictors from target."""

    columns_to_drop = [
        "UDI",
        "Product ID",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ]

    X = data.drop(columns=columns_to_drop)
    y = data[TARGET]

    return X, y


# --------------------------------------------------
# 5. Build preprocessing pipeline
# --------------------------------------------------

def build_preprocessor():
    """Build preprocessing steps for all models."""

    numeric_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Diff temperature",
        "Power",
    ]

    categorical_features = ["Type"]

    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                numeric_features,
            ),
            (
                "categorical",
                categorical_transformer,
                categorical_features,
            ),
        ]
    )

    return preprocessor


# --------------------------------------------------
# 6. Define machine learning models
# --------------------------------------------------

def build_models(y_train):
    """Create the five candidate classification models."""

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced",
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced_subsample",
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    return models


# --------------------------------------------------
# 7. Select classification threshold
# --------------------------------------------------

def find_best_threshold(model, X_validation, y_validation):
    """
    Find the probability threshold that produces
    the highest F1-score on the validation dataset.
    """

    probabilities = model.predict_proba(X_validation)[:, 1]

    best_threshold = 0.50
    best_f1 = -1
    best_precision = -1

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        current_precision = precision_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        # Prefer higher precision when F1 scores tie
        if (
            current_f1 > best_f1
            or (
                np.isclose(current_f1, best_f1)
                and current_precision > best_precision
            )
        ):

            best_f1 = current_f1
            best_precision = current_precision
            best_threshold = float(threshold)

    return best_threshold, best_f1


# --------------------------------------------------
# 8. Calculate evaluation metrics
# --------------------------------------------------

def evaluate_model(model, X, y, threshold):
    """
    Evaluate a model using a specified probability threshold.
    """

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {

        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),

        "f1_score": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),

        "pr_auc": float(
            average_precision_score(
                y,
                probabilities,
            )
        ),
    }

    return predictions, metrics


# --------------------------------------------------
# 9. Train and track all models with MLflow
# --------------------------------------------------

def train_model():

    # Load data
    data = load_data()

    # Separate predictors and target
    X, y = prepare_data(data)

    # First split: 80% development, 20% testing
    X_development, X_test, y_development, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    # Second split: 75% training, 25% validation
    # of the development data
    X_train, X_validation, y_train, y_validation = (
        train_test_split(
            X_development,
            y_development,
            test_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_development,
        )
    )

    # Display dataset split
    print("\n" + "=" * 55)
    print("DATASET SPLIT")
    print("=" * 55)

    print(f"Training records:   {len(X_train)}")
    print(f"Validation records: {len(X_validation)}")
    print(f"Testing records:    {len(X_test)}")

    # Build models using training data only
    models = build_models(y_train)

    # Store results
    comparison_results = {}
    threshold_results = {}

    # Create directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Train each model
    for model_name, estimator in models.items():

        print("\n" + "=" * 55)
        print(f"TRAINING: {model_name}")
        print("=" * 55)

        # Create preprocessing and model pipeline
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        # Start MLflow run
        with mlflow.start_run(run_name=model_name):

            # Record parameters
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("test_size", TEST_SIZE)
            mlflow.log_param(
                "validation_size",
                VALIDATION_SIZE,
            )
            mlflow.log_param(
                "training_rows",
                len(X_train),
            )
            mlflow.log_param(
                "validation_rows",
                len(X_validation),
            )
            mlflow.log_param(
                "testing_rows",
                len(X_test),
            )
            mlflow.log_param(
                "features",
                json.dumps(list(X.columns)),
            )

            # Train model
            pipeline.fit(X_train, y_train)

            # Find best threshold using validation data
            best_threshold, validation_f1 = find_best_threshold(
                pipeline,
                X_validation,
                y_validation,
            )

            print("\nTHRESHOLD SELECTION")
            print(f"Selected threshold: {best_threshold:.2f}")
            print(f"Validation F1-score: {validation_f1:.4f}")

            # Evaluate on validation data
            _, validation_metrics = evaluate_model(
                pipeline,
                X_validation,
                y_validation,
                best_threshold,
            )

            # Evaluate on untouched test data
            predictions, test_metrics = evaluate_model(
                pipeline,
                X_test,
                y_test,
                best_threshold,
            )

            # Record selected threshold
            mlflow.log_param(
                "selected_threshold",
                best_threshold,
            )

            # Record validation metrics
            mlflow.log_metrics({
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            })

            # Record test metrics
            mlflow.log_metrics({
                f"test_{key}": value
                for key, value in test_metrics.items()
            })

            # Log model in MLflow
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
            )

            # Save model locally
            if model_name == "Gradient Boosting":

                model_path = GRADIENT_BOOSTING_MODEL_PATH

                # Save the selected threshold used by inference
                threshold_config = {
                    "gradient_boosting": {
                        "threshold": best_threshold
                    }
                }

                with open(
                    INFERENCE_THRESHOLD_PATH,
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        threshold_config,
                        file,
                        indent=4,
                    )

                print(
                    f"Inference threshold saved to: "
                    f"{INFERENCE_THRESHOLD_PATH}"
                )

            else:

                model_filename = (
                    model_name.lower().replace(" ", "_")
                    + ".joblib"
                )

                model_path = MODEL_DIR / model_filename

            joblib.dump(pipeline, model_path)

            # Save test metrics
            metrics_path = (
                REPORT_DIR
                / f"{model_name.lower().replace(' ', '_')}_metrics.json"
            )

            with open(
                metrics_path,
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(test_metrics, file, indent=4)

            # Store comparison results
            comparison_results[model_name] = {
                "selected_threshold": best_threshold,
                **test_metrics,
            }

            threshold_results[model_name] = {
                "selected_threshold": best_threshold,
                "validation_f1_score": validation_f1,
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
            }

            # Print test evaluation
            print("\nTEST DATASET EVALUATION")

            for metric, value in test_metrics.items():

                print(f"{metric}: {value:.4f}")

            print("\nCLASSIFICATION REPORT")

            print(
                classification_report(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            print(f"Model saved to: {model_path}")

            print(
                "MLflow run ID:",
                mlflow.active_run().info.run_id,
            )

    # --------------------------------------------------
    # 10. Save model comparison report
    # --------------------------------------------------

    comparison_df = pd.DataFrame(
        comparison_results
    ).T

    comparison_df = comparison_df.sort_values(
        by="pr_auc",
        ascending=False,
    )

    comparison_df.to_json(
        COMPARISON_REPORT_PATH,
        orient="index",
        indent=4,
    )

    # Save threshold report
    with open(
        THRESHOLD_REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            threshold_results,
            file,
            indent=4,
        )

    # Display comparison
    print("\n" + "=" * 55)
    print("MODEL COMPARISON - TEST DATA")
    print("=" * 55)

    print(comparison_df)

    print(
        f"\nComparison report saved to: "
        f"{COMPARISON_REPORT_PATH}"
    )

    print(
        f"\nThreshold report saved to: "
        f"{THRESHOLD_REPORT_PATH}"
    )

    print("\nALL MODEL TRAINING RUNS COMPLETED")


# --------------------------------------------------
# 11. Execute training
# --------------------------------------------------

if __name__ == "__main__":
    train_model()
