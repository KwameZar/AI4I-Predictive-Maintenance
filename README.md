# AI4I Predictive Maintenance System

An end-to-end machine learning engineering project for predicting machine failures using the **AI4I 2020 Predictive Maintenance Dataset**.

This project demonstrates the development and deployment of a machine learning system, covering data preparation, feature engineering, model experimentation, threshold optimisation, experiment tracking, REST API development, Docker containerisation, automated testing, CI/CD, prediction logging and statistical input drift analysis.

---

## 1. Project Overview

Unexpected machine failures can result in equipment downtime, increased maintenance costs and reduced industrial productivity.

Predictive maintenance uses operational data to identify patterns associated with equipment failure. Machine learning can support this process by estimating the likelihood of failure based on machine operating conditions.

This project develops a binary classification system using the AI4I 2020 Predictive Maintenance Dataset.

The system accepts machine operating measurements and produces:

- A predicted machine failure outcome.
- An estimated probability of failure.
- A classification based on the selected model decision threshold.

Beyond model development, the project demonstrates how a trained model can be integrated into an application and deployed through a REST API.

### Key capabilities

- Data exploration and feature engineering.
- Training and comparison of multiple classification algorithms.
- MLflow experiment tracking.
- Validation-based classification threshold optimisation.
- Model persistence and reusable inference.
- FastAPI REST API for model serving.
- Docker and Docker Compose deployment.
- Automated testing with pytest.
- GitHub Actions CI/CD.
- SQLite-based prediction logging.
- Statistical input drift analysis.
- Model inference benchmarking.
- Optional Streamlit prediction interface.

---

## 2. Problem Statement

Industrial machines operate under different conditions, and unexpected failures can disrupt production and increase maintenance costs.

The objective of this project is to develop a machine learning system capable of identifying potential machine failures using operational measurements.

The problem is formulated as a binary classification task:

| Prediction | Meaning |
|---|---|
| `0` | No machine failure predicted |
| `1` | Machine failure predicted |

The project pays particular attention to class imbalance because machine failures are less frequent than normal operating conditions.

Consequently, model evaluation considers not only accuracy but also precision, recall, F1-score and Precision-Recall AUC.

---

## 3. Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset**, obtained from Kaggle.

**Dataset author:** Stephan Matzka

**Dataset source:** [AI4I 2020 Predictive Maintenance Dataset – Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)

The dataset contains 10,000 observations and 14 columns describing machine operating conditions and failure information.

The input variables used in the modelling workflow include:

- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.
- Machine type.

The target variable is `Machine failure`.

The dataset is also available through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

### Download and setup

The raw dataset is not included in this GitHub repository.

To reproduce the project:

1. Visit the [Kaggle dataset page](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020).
2. Download the dataset.
3. Extract the CSV file.
4. Place it in the following directory:

```text
Data/
└── Raw/
    └── ai4i2020.csv
```

---

## 4. System Architecture

The following diagram illustrates the main components of the predictive maintenance system, from model development to prediction serving, deployment and input drift analysis.

```mermaid
flowchart TD
    A["AI4I 2020 Dataset"] --> B["Data Preparation"]
    B --> C["Feature Engineering"]
    C --> D["Model Training and Evaluation"]
    D --> E["MLflow Experiment Tracking"]
    D --> F["Threshold Optimisation"]
    F --> G["Saved Model and Threshold"]

    G --> H["Reusable Prediction Module"]

    H --> I["FastAPI REST API"]
    H --> J["Streamlit Interface"]

    I --> K["Machine Failure Prediction"]
    K --> L["SQLite Prediction Logging"]

    L --> M["Statistical Input Drift Analysis"]
    A --> M
    M --> N["Drift Monitoring JSON Report"]

    I --> O["Docker Container"]
    O --> P["Docker Compose Deployment"]

    Q["GitHub Actions CI/CD"] --> R["Automated Tests"]
    Q --> S["Docker Image Build and Publishing"]
```

The Streamlit interface and FastAPI API both use the reusable prediction module. The FastAPI service is the primary REST API deployment path, while Streamlit provides an additional interactive demonstration interface.

---

## 5. Exploratory Data Analysis

Exploratory data analysis was conducted to understand the dataset and investigate relationships between machine operating conditions and failure events.

The analysis included:

- Dataset structure and distributions.
- Machine failure distribution.
- Relationships between operating measurements.
- Differences between failure and non-failure observations.
- Correlation analysis.
- Investigation of potential relationships between engineered features and failure outcomes.

The exploratory analysis is contained in:

```text
Notebooks/01_data_exploration.ipynb
```

The modelling workflow is documented in:

```text
Notebooks/02_Modeling.ipynb
```

---

## 6. Feature Engineering

Two additional features were engineered from the original machine measurements.

### Difference in temperature

This feature captures the difference between process temperature and air temperature.

```python
Diff temperature = Process temperature - Air temperature
```

### Speed-torque feature

A derived feature was created by multiplying rotational speed by torque.

```python
Power = Rotational speed * Torque
```

This is used as a derived speed-torque feature in the model. It is not represented as a measurement of physical power in watts.

The feature engineering implementation is located in:

```text
Src/features.py
```

The same feature engineering logic is reused during model training and inference to maintain consistency.

---

## 7. Model Development and Experiment Tracking

Multiple classification algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost

### Data preprocessing

Numerical features are standardised using `StandardScaler`.

The categorical machine type is transformed using `OneHotEncoder`.

The preprocessing steps are combined with the classification models using Scikit-learn's `ColumnTransformer` and `Pipeline`.

The modelling workflow also excludes identifiers and failure-related target components from the predictors to reduce data leakage.

### Data splitting

The dataset is divided into three stratified subsets:

| Dataset | Proportion |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

The validation set is used for threshold selection, while the test set is reserved for final model evaluation.

### MLflow experiment tracking

MLflow is used to track model experiments.

The training pipeline records:

- Model parameters.
- Validation metrics.
- Test metrics.
- Model artefacts.

The experiment is named:

```text
AI4I Predictive Maintenance
```

The tracking database is stored locally in:

```text
mlflow.db
```

This provides a record of model experiments and supports comparison between candidate algorithms.

---

## 8. Classification Threshold Optimisation

A default classification threshold of 0.50 is not necessarily the most appropriate choice for an imbalanced predictive maintenance problem.

Instead of relying exclusively on the default threshold, this project evaluates multiple classification thresholds using the validation dataset.

Thresholds are tested from 0.05 to 0.95 in increments of 0.01.

The selected threshold maximises validation F1-score, with precision used as a tie-breaker.

The selected threshold is then applied during inference.

The latest training run selected:

```text
Gradient Boosting threshold: 0.27
```

The threshold configuration is saved in:

```text
Reports/model_thresholds.json
```

This approach separates model training, threshold selection and final test evaluation.

---

## 9. Model Evaluation

The models are evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.

Because failure events are relatively uncommon, PR-AUC, precision and recall are particularly useful for understanding model performance.

### Latest test-set results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 96.55% | 49.25% | 48.53% | 48.89% | 93.01% | 47.14% |
| Decision Tree | 98.05% | 77.36% | 60.29% | 67.77% | 79.84% | 47.99% |
| Random Forest | 98.70% | 85.00% | 75.00% | 79.69% | 96.91% | 85.40% |
| Gradient Boosting | 98.95% | 85.07% | 83.82% | 84.44% | 97.32% | 89.31% |
| XGBoost | 98.80% | 84.38% | 79.41% | 81.82% | 96.99% | 85.67% |

### Selected model

**Gradient Boosting Classifier**

The Gradient Boosting model achieved the strongest F1-score and PR-AUC among the evaluated candidates in the latest experiment.

Its test-set performance was:

- Accuracy: 98.95%
- Precision: 85.07%
- Recall: 83.82%
- F1-score: 84.44%
- ROC-AUC: 97.32%
- PR-AUC: 89.31%

The test set contains 2,000 observations, including 68 failure cases.

At the selected operating threshold, the model identified approximately 57 of the 68 failure cases.

These results represent performance on the dataset's held-out test set. They do not establish equivalent performance in a real industrial environment.

### Saved model

The trained preprocessing pipeline and Gradient Boosting classifier are saved together using Joblib.

```text
Models/gradient_boosting_model_v2.joblib
```

---

## 10. Model Explainability

SHAP (SHapley Additive exPlanations) was used in the exploratory modelling work to investigate the contribution of individual features to model predictions.

The explainability work includes:

- Gradient Boosting feature importance.
- SHAP summary visualisation.

The associated visualisations are maintained in the project notebooks.

These analyses help investigate which machine operating measurements influence model predictions. Feature importance and SHAP values should be interpreted as model explanations, not as proof of physical causation.

---

## 11. Model Inference and Prediction Module

A reusable prediction module separates model inference from the user interface and API implementation.

Location:

```text
Src/predict.py
```

The module:

1. Loads the saved Gradient Boosting pipeline.
2. Loads the selected inference threshold.
3. Applies the shared feature engineering logic.
4. Generates a failure probability.
5. Applies the selected threshold to produce a binary prediction.

The model and threshold are cached to avoid unnecessary repeated loading.

This makes the inference functionality reusable across different application interfaces.

---

## 12. Model Benchmarking

A benchmarking module was developed to compare inference performance across the five saved classification models.

Location:

```text
Src/benchmark.py
```

The benchmarking process evaluates:

- Single-record inference latency.
- Mean inference time.
- Median inference time.
- Batch inference time.
- Estimated throughput.

### Benchmark results

| Model | Single mean (ms) | Single median (ms) | Batch mean (ms) | Throughput (records/sec) |
|---|---:|---:|---:|---:|
| Logistic Regression | 5.06 | 4.56 | 5.09 | 19,658.96 |
| Decision Tree | 5.03 | 4.60 | 4.98 | 20,071.25 |
| Random Forest | 41.91 | 41.01 | 40.41 | 2,474.40 |
| Gradient Boosting | 3.92 | 3.85 | 4.39 | 22,790.08 |
| XGBoost | 7.30 | 7.29 | 8.09 | 12,362.48 |

The batch benchmark repeats the same input record 100 times. These results provide a controlled comparison of model inference performance; they should not be interpreted as a production load test or a guarantee of real-world API throughput.

---

## 13. FastAPI Model Serving

A REST API was developed using FastAPI to expose the trained model for external applications.

Location:

```text
Src/api.py
```

The API provides the following endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check |
| `/predict` | POST | Generate a machine failure prediction |

FastAPI also provides automatically generated interactive API documentation.

When the API is running, documentation is available at:

```text
http://localhost:8000/docs
```

### Example prediction request

```json
{
  "Type": "M",
  "Air temperature [K]": 300.0,
  "Process temperature [K]": 310.0,
  "Rotational speed [rpm]": 1500,
  "Torque [Nm]": 45.0,
  "Tool wear [min]": 120
}
```

### Example response

```json
{
  "prediction": 0,
  "failure_probability": 0.0017134363884099247,
  "threshold": 0.27,
  "result": "No machine failure predicted"
}
```

The response includes the predicted class, estimated failure probability, selected threshold and human-readable interpretation.

---

## 14. Docker Containerisation

The FastAPI application is packaged using Docker.

The Docker image includes:

- Python runtime.
- API dependencies.
- Source code required for inference.
- Saved Gradient Boosting model.
- Selected inference threshold configuration.

The container runs the FastAPI application using Uvicorn.

### Docker image

```text
kwamezar/ai4i-predictive-maintenance:latest
```

Docker Hub:

[AI4I Predictive Maintenance – Docker Hub](https://hub.docker.com/r/kwamezar/ai4i-predictive-maintenance)

### Docker Compose

Docker Compose is used to manage the API container and persistent monitoring storage.

The SQLite prediction database is mounted through a named Docker volume so that prediction records persist when the container is stopped or recreated.

Before starting the service for the first time, create the external volume:

```bash
docker volume create ai4i-monitoring-data
```

Build and start the application:

```bash
docker compose up -d --build
```

Check the running containers:

```bash
docker compose ps
```

The API can then be accessed at:

```text
http://localhost:8000
```

---

## 15. Prediction Logging and Drift Analysis

### Prediction logging

The API records prediction requests and their corresponding outputs in a SQLite database.

Implementation:

```text
Src/monitoring.py
```

The stored information includes:

- Prediction timestamp.
- Machine type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.
- Predicted class.
- Estimated failure probability.
- Applied classification threshold.

The database path can be configured using:

```text
MONITORING_DB_PATH
```

The Docker deployment uses a persistent volume for the monitoring database.

### Statistical input drift analysis

The project includes a drift analysis module:

```text
Src/drift_monitoring.py
```

It compares reference data with prediction records stored in the monitoring database.

The implementation uses statistical methods including:

- Kolmogorov-Smirnov (KS) test.
- Population Stability Index (PSI).
- Chi-square test.

The analysis covers numerical and categorical input features.

### Drift report generation

A separate module generates a JSON report:

```text
Src/drift_monitoring_report.py
```

Run the report generator locally using:

```bash
python -m Src.drift_monitoring_report
```

The generated report is saved at:

```text
Reports/drift_monitoring_report.json
```

**Monitoring scope:** Prediction logging and drift analysis are implemented, but drift analysis is manually executed. The project does not currently provide scheduled drift checks, automated alerts, ground-truth performance monitoring or automatic model retraining. The reference dataset must also be available locally when running the drift analysis.

Input drift indicates a change in the distribution of incoming data. It does not, by itself, establish that model prediction accuracy has deteriorated.

---

## 16. Automated Testing

Automated testing is implemented using pytest.

The current test suite contains 18 tests covering:

| Test module | Number of tests |
|---|---:|
| `test_api.py` | 3 |
| `test_predict.py` | 1 |
| `test_features.py` | 3 |
| `test_drift_monitoring.py` | 7 |
| `test_drift_monitoring_report.py` | 4 |
| **Total** | **18** |

The tests cover API functionality, prediction, feature engineering, statistical drift calculations and report generation.

Run the complete test suite:

```bash
pytest
```

Latest verified result:

```text
18 passed
```

---

## 17. CI/CD with GitHub Actions

GitHub Actions is used to automate testing and Docker image publishing.

The workflow supports:

- Automated test execution.
- Docker image building.
- Docker Hub authentication using repository secrets.
- Publishing the Docker image.
- Tagging images with `latest` and the corresponding commit SHA.

The workflow runs on pushes to the `main` and `feature/ml-engineering-upgrade` branches.

Pull requests targeting `main` trigger automated tests.

Successful workflow runs provide evidence that the implemented tests pass and the Docker image can be built and published through the configured pipeline.

---

## 18. Streamlit Application

An optional interactive Streamlit application is included in the project.

Location:

```text
App/app.py
```

The application allows users to enter machine operating measurements and receive a prediction.

It displays:

- Predicted machine failure outcome.
- Estimated failure probability.
- Risk classification.
- A user-friendly explanation.

### Risk classification

The Streamlit interface uses the following probability bands:

| Failure probability | Risk level |
|---|---|
| Below 20% | Low |
| 20% to below 50% | Moderate |
| 50% to below 80% | High |
| 80% and above | Critical |

These are presentation categories used by the interface. They are separate from the model's binary classification threshold of 0.27 and are not independently validated industrial risk thresholds.

The FastAPI service is the primary REST API deployment path. Streamlit provides an additional interactive demonstration interface.

---

## 19. Project Structure

The main project components are organised as follows:

```text
AI4I-Predictive-Maintenance/
│
├── App/
│   └── app.py
│
├── Data/
│   ├── Raw/
│   └── Processed/
│
├── Models/
│   └── gradient_boosting_model_v2.joblib
│
├── Notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_Modeling.ipynb
│
├── Reports/
│   ├── model_comparison.json
│   ├── threshold_comparison.json
│   ├── model_thresholds.json
│   └── drift_monitoring_report.json
│
├── Src/
│   ├── api.py
│   ├── benchmark.py
│   ├── drift_monitoring.py
│   ├── drift_monitoring_report.py
│   ├── features.py
│   ├── monitoring.py
│   ├── predict.py
│   └── train.py
│
├── Tests/
│   ├── test_api.py
│   ├── test_drift_monitoring.py
│   ├── test_drift_monitoring_report.py
│   ├── test_features.py
│   └── test_predict.py
│
├── .github/
│   └── workflows/
│
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── requirements-api.txt
├── requirements.txt
└── README.md
```

The raw dataset, virtual environment, local databases and other generated files may be excluded from version control.

---

## 20. Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Data analysis | Pandas, NumPy, SciPy |
| Machine learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Experiment tracking | MLflow |
| Model persistence | Joblib |
| API development | FastAPI, Uvicorn |
| Interactive application | Streamlit |
| Database | SQLite |
| Drift analysis | SciPy and statistical methods |
| Testing | Pytest, HTTPX |
| Containerisation | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Visualisation | Matplotlib, Seaborn |
| Development | Jupyter Notebook, VS Code, Git, GitHub |

---

## 21. Installation and Local Setup

### Prerequisites

- Python 3.12.
- Git.
- Docker Desktop (for container deployment).

### Clone the repository

```bash
git clone https://github.com/KwameZar/AI4I-Predictive-Maintenance.git
```

Navigate into the project:

```bash
cd AI4I-Predictive-Maintenance
```

### Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
```

### Dataset setup

Download the AI4I 2020 Predictive Maintenance Dataset from [Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) and place the CSV file at:

```text
Data/Raw/ai4i2020.csv
```

### Run model training

```powershell
python -m Src.train
```

This executes the training workflow, evaluates candidate models, selects the Gradient Boosting threshold and saves the relevant model and report artefacts.

### Run the API locally

```powershell
uvicorn Src.api:app --reload
```

Open the interactive API documentation:

```text
http://localhost:8000/docs
```

### Run the Streamlit application

```powershell
streamlit run App/app.py
```

### Run tests

```powershell
pytest
```

### Run benchmarking

```powershell
python -m Src.benchmark
```

### Run drift report generation

```powershell
python -m Src.drift_monitoring_report
```

The drift analysis requires the reference dataset and sufficient prediction records in the monitoring database.

---

## 22. Limitations and Future Improvements

This project is a machine learning engineering and demonstration project, not a validated industrial predictive maintenance product.

The model was evaluated using the AI4I 2020 dataset. Its performance may differ when applied to real industrial equipment and sensor environments.

Further work could include:

- Validation using real-world industrial sensor data.
- Probability calibration.
- Cost-sensitive threshold optimisation based on maintenance requirements.
- Automated drift monitoring and alerting.
- Ground-truth-based model performance monitoring.
- Automated retraining and model version management.
- More extensive load and stress testing of the API.
- Cloud deployment.
- Integration with industrial sensor systems and maintenance-management platforms.

---

## 23. AI Assistance and Acknowledgements

AI tools, including ChatGPT, were used as supporting tools during the development of this project.

AI assistance was used to support activities such as:

- Exploring implementation approaches and architectural decisions.
- Debugging and troubleshooting code.
- Reviewing implementation choices and identifying potential improvements.
- Improving technical documentation and project organisation.

The project was developed iteratively, with implementation decisions, code execution, testing and verification carried out throughout the development process.

AI assistance was used as a development aid rather than a substitute for understanding, testing or validating the system. Responsibility for the final implementation, its limitations and the interpretation of its results rests with the project author.

---

## 24. Disclaimer

This project is intended for educational, research and demonstration purposes.

The model's predictions should not be used as the sole basis for real-world industrial maintenance or safety decisions without further validation, domain expertise and appropriate operational safeguards.

---

## Author

**Kwame Zar**

GitHub: [KwameZar](https://github.com/KwameZar)

Project repository: [AI4I Predictive Maintenance](https://github.com/KwameZar/AI4I-Predictive-Maintenance)

Docker Hub: [AI4I Predictive Maintenance API](https://hub.docker.com/r/kwamezar/ai4i-predictive-maintenance)