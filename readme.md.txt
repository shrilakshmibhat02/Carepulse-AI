CarePulse AI

CarePulse AI is an end-to-end machine learning portfolio project for predicting 30-day hospital readmission risk using synthetic hospital admission data together with the first 48 hours of vitals and laboratory measurements.

The project demonstrates a complete healthcare ML workflow including data preparation, time-series feature engineering, clinical-style indicators, model training and selection, evaluation, explainability, patient-level risk reasons, automated prediction, testing, and an end-to-end pipeline.

Important: This project uses synthetic data and educational clinical-style indicators. It is not clinically validated, is not a medical device, and must not be used for real patient-care decisions.

1. Project Objective

The goal of CarePulse AI is to predict whether a patient will be readmitted within 30 days after discharge.

Target

readmitted_30d

Binary classification:

0 = Not readmitted within 30 days

1 = Readmitted within 30 days

The project also produces:

Readmission probability

Predicted readmission class

Risk band

Patient-level risk reasons

Global feature importance

Model evaluation reports

2. Project Workflow

admissions.csv
      +
vitals_labs_48h.csv
      ↓
feature_engineering.py
      ↓
generated_model_features.csv
      ↓
clinical_indicators.py
      ↓
generated_model_features_with_indicators.csv
      ↓
train_model.py
      ↓
carepulse_best_model.joblib
      ↓
feature_importance.py
      ↓
predict.py
      ↓
final_predictions_with_reasons.csv

The complete workflow can also be executed using:

python run_pipeline.py

3. Project Structure

CarePulse_Project/
│
├── README.md
├── requirements.txt
├── run_pipeline.py
│
├── data/
│   ├── admissions.csv
│   ├── vitals_labs_48h.csv
│   ├── generated_model_features.csv
│   └── generated_model_features_with_indicators.csv
│
├── src/
│   ├── explore_data.py
│   ├── feature_engineering.py
│   ├── clinical_indicators.py
│   ├── train_model.py
│   ├── risk_reasoner.py
│   ├── predict.py
│   └── feature_importance.py
│
├── tests/
│   └── test_project.py
│
└── outputs/
    ├── carepulse_best_model.joblib
    ├── metrics.json
    ├── model_comparison.csv
    ├── model_input_columns.json
    ├── confusion_matrix.png
    ├── precision_recall_curve.png
    ├── predictions_sample.csv
    ├── final_predictions_with_reasons.csv
    ├── feature_importance.csv
    └── feature_importance.png

4. Dataset

The project uses a synthetic healthcare dataset created for portfolio and learning purposes.

admissions.csv

Contains one row per hospital admission and includes patient-level information such as:

Admission ID

Patient ID

Train/test split

Demographic information

Diagnosis-related fields

Comorbidity information

Previous admission-related features

Target variable: readmitted_30d

vitals_labs_48h.csv

Contains repeated measurements collected during the first 48 hours of admission.

Examples include:

Heart rate

Systolic blood pressure

Respiratory rate

Temperature

Oxygen saturation

Creatinine

Lactate

White blood cell count

Sodium

Haemoglobin

Altered mental status

Each admission contains multiple observations over time.

5. Exploratory Data Analysis

The script:

src/explore_data.py

is used to inspect the source data and understand:

Dataset shape

Column types

Missing values

Target distribution

Train/test split

Basic descriptive statistics

Run with:

python src/explore_data.py

6. Feature Engineering

The script:

src/feature_engineering.py

converts repeated 48-hour measurements into one row per admission.

For each measurement, the following types of features are generated:

Latest value

Mean

Minimum

Maximum

Standard deviation

Slope over time

Missing-value rate

Examples:

heart_rate_latest
heart_rate_mean
heart_rate_max
heart_rate_slope_per_hour

oxygen_saturation_min
oxygen_saturation_std
oxygen_saturation_slope_per_hour

creatinine_latest
creatinine_slope_per_hour

The generated file is:

data/generated_model_features.csv

Run with:

python src/feature_engineering.py

7. Clinical-Style Indicators

The script:

src/clinical_indicators.py

creates additional educational clinical-style indicators.

These include:

Shock Index

heart_rate_latest / systolic_bp_latest

qSOFA-like Score

Uses:

Respiratory rate

Systolic blood pressure

Altered mental status

Oxygen Instability Score

Uses:

Minimum oxygen saturation

Oxygen trend

Oxygen variability

Renal Risk Score

Uses:

Chronic kidney disease

Latest creatinine

Creatinine trend

Infection Risk Score

Uses:

Maximum temperature

WBC

Lactate

Primary diagnosis

Lab Missingness Index

Average missingness across selected laboratory measurements.

Clinical Deterioration Score

A synthetic weighted composite score combining several risk indicators.

The resulting dataset is saved as:

data/generated_model_features_with_indicators.csv

Run with:

python src/clinical_indicators.py

8. Model Training

The script:

src/train_model.py

trains and compares three machine learning models:

Logistic Regression

Gradient Boosting

Random Forest

Preprocessing

Numerical features:

Median imputation

Standard scaling

Categorical features:

Most-frequent imputation

One-hot encoding

Identifiers are excluded from training:

admission_id
patient_id
data_split
readmitted_30d

Model Selection

The supplied training split is further divided into:

Model-fit training data

Validation data

The validation set is used for:

Model comparison

Threshold selection

The final test split remains untouched until final evaluation.

The primary model-selection metric is:

PR-AUC

This is useful for imbalanced binary classification problems where the positive class is especially important.

Threshold Optimization

The classification threshold is selected using validation F1-score rather than always using 0.50.

Saved Model

The selected model is retrained on the complete training set and saved as:

outputs/carepulse_best_model.joblib

Run with:

python src/train_model.py

9. Evaluation Metrics

The project evaluates the final model using:

ROC-AUC

PR-AUC

Precision

Recall

F1-score

Confusion matrix

Classification report

Outputs include:

outputs/metrics.json
outputs/model_comparison.csv
outputs/confusion_matrix.png
outputs/precision_recall_curve.png

The exact results depend on the current dataset and training run. For the latest metrics, inspect:

outputs/metrics.json

10. Feature Importance

The script:

src/feature_importance.py

uses permutation feature importance.

Permutation importance measures how much model performance decreases when a feature is randomly shuffled.

This makes the explainability method compatible with the full trained pipeline regardless of whether the selected classifier is:

Logistic Regression

Gradient Boosting

Random Forest

Outputs:

outputs/feature_importance.csv
outputs/feature_importance.png

Run with:

python src/feature_importance.py

Feature importance indicates predictive usefulness, not causation or clinical significance.

11. Risk Reasoning

The script:

src/risk_reasoner.py

provides patient-level reason codes using understandable rule-based indicators.

Possible reasons include:

Multiple prior admissions

High comorbidity burden

Low oxygen saturation

Elevated creatinine

Elevated lactate

High deterioration score

High qSOFA-like score

Elevated shock index

Renal risk indicators

Infection risk indicators

These reason codes are intended to make the final prediction output easier to interpret.

12. Final Prediction

The script:

src/predict.py

loads:

The generated clinical feature dataset

The trained model

The selected decision threshold

The saved training feature schema

It then generates predictions for the test split.

Output:

outputs/final_predictions_with_reasons.csv

Important output columns include:

admission_id
readmitted_30d
readmission_probability
predicted_readmitted_30d
risk_band
risk_reasons

Run with:

python src/predict.py

13. Risk Bands

Predicted probabilities are converted into educational risk bands.

Probability < 0.25       → Low
0.25 to < 0.50          → Medium
0.50 to < 0.75          → High
Probability >= 0.75     → Critical

These thresholds are for portfolio demonstration only.

14. End-to-End Pipeline

The file:

run_pipeline.py

runs the complete project automatically.

It executes:

1. explore_data.py
2. feature_engineering.py
3. clinical_indicators.py
4. train_model.py
5. feature_importance.py
6. predict.py

Run:

python run_pipeline.py

A successful run should finish with:

CAREPULSE AI PIPELINE COMPLETED SUCCESSFULLY

15. Testing

The project includes:

tests/test_project.py

The tests validate:

Required files

Required dataset columns

Unique admission IDs

Train/test splits

Binary target

Vitals-to-admission consistency

Clinical indicator columns

One row per admission after feature engineering

Model loading

Removal of identifiers from ML inputs

Saved model schema

Evaluation metrics

Prediction probabilities

Binary prediction classes

Valid risk bands

Test prediction row count

Feature importance output

Run:

python -m unittest discover -s tests -p "test_*.py" -v

Successful execution should end with:

OK

16. Installation

Create virtual environment

Windows:

python -m venv .venv

Activate:

.venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

Typical dependencies include:

pandas
numpy
scikit-learn
matplotlib
joblib

17. Running the Project

From the project root:

python run_pipeline.py

Or run individual modules:

python src/explore_data.py
python src/feature_engineering.py
python src/clinical_indicators.py
python src/train_model.py
python src/feature_importance.py
python src/predict.py

Then run tests:

python -m unittest discover -s tests -p "test_*.py" -v

18. Key Outputs

After a successful pipeline run, the main artifacts are:

Trained model

outputs/carepulse_best_model.joblib

Model metrics

outputs/metrics.json

Model comparison

outputs/model_comparison.csv

Prediction results

outputs/final_predictions_with_reasons.csv

Confusion matrix

outputs/confusion_matrix.png

Precision-recall curve

outputs/precision_recall_curve.png

Feature importance

outputs/feature_importance.csv
outputs/feature_importance.png

19. Technologies Used

Python

Pandas

NumPy

Scikit-learn

Matplotlib

Joblib

Object-oriented / modular Python structure

Machine Learning Pipelines

Feature Engineering

Classification

Model Explainability

Automated Testing

20. Key Machine Learning Concepts Demonstrated

This project demonstrates:

Binary classification

Healthcare-style tabular data processing

Time-series aggregation

Missing-value handling

Feature engineering

Clinical-style derived features

Categorical encoding

Feature scaling

Train/validation/test separation

Model comparison

PR-AUC-based selection

Threshold optimization

Class imbalance handling

Model persistence

Feature importance

Rule-based explainability

Automated prediction pipeline

Unit/integration-style project validation

21. Limitations

This project has several important limitations:

The dataset is synthetic.

The clinical-style indicators are educational and not clinically validated.

Model performance on synthetic data does not imply performance on real hospital data.

No external hospital validation has been performed.

No prospective clinical evaluation has been performed.

Risk bands are portfolio thresholds rather than medically validated thresholds.

Patient-level reason codes are explanatory rules and not causal explanations.

Real healthcare deployment would require strong privacy, security, governance, clinician review, bias analysis, monitoring, and regulatory assessment.

22. Future Improvements

Potential future improvements include:

SHAP-based local explanations

FastAPI prediction API

Streamlit dashboard

Docker containerization

MLflow experiment tracking

Model calibration

Cross-validation

Hyperparameter tuning

Data drift monitoring

Fairness evaluation

Model versioning

CI/CD pipeline

Cloud deployment

Real-time model monitoring

Power BI analytics dashboard

23. Disclaimer

CarePulse AI is a portfolio and educational machine learning project.

It is not intended to diagnose disease, recommend treatment, replace clinical judgment, or support real patient-care decisions.

Any real-world healthcare implementation would require:

Real clinical data validation

Hospital-specific evaluation

Clinician oversight

Privacy and security review

Bias and fairness evaluation

Regulatory assessment

Continuous monitoring

Author

Developed as an end-to-end healthcare machine learning portfolio project demonstrating practical skills in data science, machine learning, explainability, automation, and software project organization.