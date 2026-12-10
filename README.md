# ⚙️ AI4I Predictive Maintenance

An end-to-end machine learning project for predicting machine failure using the **AI4I 2020 Predictive Maintenance Dataset**.

This project demonstrates a complete machine learning workflow, from exploratory data analysis and feature engineering to model development, evaluation, model explainability, automated testing, and deployment through an interactive Streamlit application.

---

## 📌 Project Overview

Unexpected machine failures can lead to equipment downtime, increased maintenance costs, and reduced productivity.

This project investigates the use of machine learning to identify patterns in machine operating conditions that are associated with machine failure.

The final system allows users to enter machine operating measurements and obtain:

- A predicted machine failure outcome
- The estimated probability of failure
- A corresponding risk classification
- A user-friendly interpretation of the prediction

The project was developed as an end-to-end machine learning prototype demonstrating how a trained model can be integrated into a reusable prediction pipeline and interactive application.

---

## 🎯 Objectives

The main objectives of this project are to:

- Explore and understand the predictive maintenance dataset
- Perform data cleaning and preprocessing
- Conduct exploratory data analysis
- Investigate relationships between machine operating variables
- Engineer additional features from existing measurements
- Train and compare multiple machine learning classification models
- Evaluate model performance using appropriate classification metrics
- Select and save a final machine learning model
- Apply SHAP for model explainability
- Build a reusable prediction module
- Implement automated testing using pytest
- Develop an interactive Streamlit application

---

## 🤖 Machine Learning Problem

This project addresses a **binary classification** problem.

The model predicts whether a machine is expected to experience a failure.

| Prediction | Meaning |
|------------|---------|
| `0` | No machine failure predicted |
| `1` | Machine failure predicted |

In addition to the predicted class, the application provides the model's estimated probability of failure.

---

## 📊 Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset**.

The dataset contains machine and process measurements that can be used to investigate patterns associated with machine failure.

The machine measurements used in the modeling workflow include:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

Additional features were engineered from these measurements as part of the project.

The raw dataset is intentionally excluded from the GitHub repository through `.gitignore`.

---

## 🔍 Exploratory Data Analysis

Exploratory data analysis was conducted to better understand the structure and characteristics of the dataset.

The analysis investigated:

- Dataset structure
- Feature distributions
- Machine failure distribution
- Relationships between machine operating variables
- Differences between failure and non-failure observations
- Potential data-quality issues
- Relationships between engineered features and machine failure

Several visualizations were created to investigate the relationship between machine measurements and the target variable.

The exploratory analysis is contained in:

```text
Notebooks/01_data_exploration.ipynb
```

---

## 🧪 Feature Engineering

Two additional features were engineered from the original machine measurements.

### Difference in Temperature

The difference between process temperature and air temperature was calculated to capture the temperature gradient between the two measurements.

```text
Diff temperature = Process temperature − Air temperature
```

### Power

Power was engineered from rotational speed and torque:

```text
Power = Rotational speed × Torque
```

These engineered features were incorporated into the modeling workflow alongside the original machine measurements.

---

## 🤖 Model Development

Several machine learning classification approaches were investigated during the modeling stage.

The modeling workflow included preprocessing of numerical and categorical features.

### Numerical Features

The numerical features were standardized using:

```text
StandardScaler
```

The numerical features include:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Difference in temperature
- Power

### Categorical Features

The machine type was transformed using:

```text
OneHotEncoder
```

The machine types were represented as:

- Type H
- Type L
- Type M

The preprocessing steps were combined with the classifier using a Scikit-learn `Pipeline` and `ColumnTransformer`.

---

## 🏆 Final Model

The final saved model is a:

**Gradient Boosting Classifier**

The trained preprocessing pipeline and classifier were saved together using **Joblib**.

This allows the complete trained pipeline to be loaded later and used for predictions without retraining the model.

The saved model is located at:

```text
Models/gradient_boosting_model.joblib
```

The saved pipeline contains:

```text
ColumnTransformer
    │
    ├── Numerical features
    │      └── StandardScaler
    │
    └── Categorical features
           └── OneHotEncoder
                    │
                    ↓
        GradientBoostingClassifier
```

---

## 📈 Model Evaluation

The classification models were evaluated using several performance metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- PR-AUC

Particular attention was given to the model's ability to identify machine failures because missing an actual failure can have important maintenance implications.

The detailed model-development and evaluation workflow is contained in:

```text
Notebooks/02_Modeling.ipynb
```

### Model Performance

The exact performance results from the final modeling experiments will be reported here based on the evaluation results generated in the modeling notebook.

|| Model | Accuracy | Precision | Recall | F1-score | PR-AUC |
|-------|----------|-----------|--------|----------|--------|
| Gradient Boosting | 99.25% | 98.18% | 79.41% | 87.80% | 89.60% |

The final Gradient Boosting model achieved **99.25% accuracy**, **98.18% precision**, **79.41% recall**, **87.80% F1-score**, and **89.60% PR-AUC** on the test set.

The confusion matrix was:

```text
[[1931    1]
 [  14   54]]

---

## 🧠 Model Explainability

**SHAP (SHapley Additive exPlanations)** was used to investigate how individual features contribute to the model's predictions.

Model explainability is important because predictive models should not only produce predictions but should also provide insight into the factors influencing those predictions.

The project includes:

- Gradient Boosting feature importance
- SHAP summary visualization

The generated visualizations include:

```text
Notebooks/gradient_boosting_feature_importance.png
Notebooks/gradient_boosting_shap_summary.png
```

These visualizations provide insight into the relative importance and contribution of the machine measurements used by the model.

---

## 🧩 Prediction Module

A reusable prediction module was developed to separate model inference from the Streamlit user interface.

The prediction functionality is located in:

```text
Src/predict.py
```

The prediction function:

```text
predict_machine_failure()
```

accepts machine measurements and returns:

1. The predicted machine failure outcome
2. The estimated probability of machine failure

The Streamlit application then uses this probability to determine the corresponding risk level and provide a user-friendly interpretation.

This separation makes the trained model easier to reuse in other applications or interfaces.

---

## 🧪 Automated Testing

Automated testing was implemented using **pytest**.

The prediction pipeline is tested to verify that:

- The prediction module can load the trained model
- Input data can be passed to the prediction function
- A prediction is successfully generated
- A failure probability is successfully returned
- The prediction output follows the expected structure

The test file is located at:

```text
Tests/test_predict.py
```

Tests can be executed using:

```bash
pytest
```

The current prediction test successfully passes.

---

## 🌐 Streamlit Application

An interactive **Streamlit** application was developed to provide a user-friendly interface for the machine learning model.

The application is located at:

```text
App/app.py
```

Users can enter the following machine measurements:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

The application automatically calculates:

```text
Diff temperature
Power
```

The prediction interface then displays:

- Machine failure prediction
- Failure probability
- Visual probability indicator
- Risk classification
- Interpretation of the predicted risk

---

## 🚦 Risk Classification

The application converts the predicted failure probability into four risk categories.

| Failure Probability | Risk Level |
|---------------------|------------|
| `< 20%` | 🟢 Low Risk |
| `20% – <50%` | 🟡 Moderate Risk |
| `50% – <80%` | 🟠 High Risk |
| `≥ 80%` | 🔴 Critical Risk |

These categories are used as a user-interface interpretation of the model's predicted probability.

They do not represent independently validated industrial risk thresholds.

---

## 📁 Project Structure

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
│   └── gradient_boosting_model.joblib
│
├── Notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_Modeling.ipynb
│   ├── correlation_matrix.png
│   ├── difftemp_vs_hdf_boxplot.png
│   ├── diff_temp_vs_mf_boxplot.png
│   ├── gradient_boosting_feature_importance.png
│   ├── gradient_boosting_shap_summary.png
│   ├── power_vs_mf_boxplot.png
│   ├── process_temperature_vs_mf_boxplot.png
│   ├── rotational_speed_vs_mf_boxplot.png
│   ├── toolwear_vs_mf_boxplot.png
│   └── torque_vs_mf_boxplot.png
│
├── Reports/
│   └── Figures/
│
├── Src/
│   └── predict.py
│
├── Tests/
│   └── test_predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🛠️ Technologies Used

### Programming

- Python

### Data Analysis

- Pandas
- NumPy

### Machine Learning

- Scikit-learn
- XGBoost

### Model Explainability

- SHAP

### Visualization

- Matplotlib
- Seaborn

### Model Persistence

- Joblib

### Application Development

- Streamlit

### Testing

- Pytest

### Development & Version Control

- Jupyter Notebook
- Git
- GitHub

---

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate into the project directory

```bash
cd AI4I-Predictive-Maintenance
```

### 3. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
```

### 4. Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install the required dependencies

```powershell
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```powershell
streamlit run App/app.py
```

The Streamlit application should then open in your browser.

---

## 🧪 Running the Tests

With the virtual environment activated, run:

```powershell
pytest
```

A successful test run should report that all implemented tests passed.

---

## ⚠️ Limitations

This project is intended as a machine learning prototype and portfolio project.

The predicted probability represents the model's estimated probability based on patterns learned from the training data.

It should not be interpreted as a guaranteed real-world probability that a machine will fail.

The risk thresholds used in the Streamlit interface are presentation thresholds and have not been validated for a specific industrial maintenance environment.

Before deployment in a real industrial setting, the system would require additional validation using representative real-world sensor data, appropriate calibration, monitoring, and domain-specific maintenance requirements.

---

## 🔮 Future Improvements

Potential future improvements include:

- More extensive hyperparameter optimization
- Cross-validation across all candidate models
- Probability calibration
- Improved handling of class imbalance
- Additional model comparison
- Model monitoring
- Real-time sensor-data integration
- Automated model retraining
- REST API deployment
- Cloud deployment
- Production monitoring and logging
- Integration with maintenance-management systems

---

## 📌 Key Outcome

This project demonstrates an end-to-end machine learning workflow for predictive maintenance.

The system brings together:

```text
Data Analysis
      ↓
Feature Engineering
      ↓
Model Development
      ↓
Model Evaluation
      ↓
SHAP Explainability
      ↓
Model Serialization
      ↓
Prediction Module
      ↓
Automated Testing
      ↓
Streamlit Application
```

The resulting application transforms machine operating measurements into a machine-failure prediction and estimated failure probability, providing a practical demonstration of how a machine learning model can be integrated into an interactive predictive-maintenance workflow.

---

## 📄 Disclaimer

This project is intended for educational, research, and demonstration purposes.

The predictions generated by the application should not be used as the sole basis for real-world maintenance or safety decisions without appropriate validation and domain expertise.

Automated Docker image publishing is configured through GitHub Actions.