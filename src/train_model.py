from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "generated_model_features_with_indicators.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET_COLUMN = "readmitted_30d"
SPLIT_COLUMN = "data_split"
ID_COLUMN = "admission_id"
RANDOM_STATE = 42

# Columns that must NOT be used as machine-learning input features.
NON_FEATURE_COLUMNS = [
    "admission_id",
    "patient_id",
    "data_split",
    "readmitted_30d",
]


def create_one_hot_encoder() -> OneHotEncoder:
    """Create an encoder compatible with recent and older Scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_dataset() -> pd.DataFrame:
    """Load and validate the prepared CarePulse feature dataset."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run feature_engineering.py and clinical_indicators.py first, then make sure generated_model_features_with_indicators.csv exists in the data folder."
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = {ID_COLUMN, SPLIT_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    actual_splits = set(
        df[SPLIT_COLUMN].dropna().astype(str).str.lower().unique()
    )
    if not {"train", "test"}.issubset(actual_splits):
        raise ValueError(
            "The data_split column must contain both 'train' and 'test'. "
            f"Found: {sorted(actual_splits)}"
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            f"The target column '{TARGET_COLUMN}' contains missing values."
        )

    return df


def build_preprocessor(
    X: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create preprocessing for numerical and categorical columns."""
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numerical_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", create_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )

    return preprocessor, numerical_columns, categorical_columns


def build_models() -> dict[str, Any]:
    """Return the three models required for the CarePulse comparison."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def find_best_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    """Choose the validation threshold that gives the highest F1-score."""
    best_threshold = 0.50
    best_f1 = -1.0

    for threshold in np.arange(0.10, 0.91, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions)
        if score > best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)

    return best_threshold, best_f1


def evaluate_probabilities(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Calculate classification metrics at a supplied threshold."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
    }


def save_confusion_matrix(
    y_true: pd.Series,
    predictions: np.ndarray,
    model_name: str,
) -> None:
    """Save the test confusion matrix as a PNG image."""
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        display_labels=["Not readmitted", "Readmitted"],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title(f"{model_name} - Test Confusion Matrix")
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)


def save_precision_recall_curve(
    y_true: pd.Series,
    probabilities: np.ndarray,
    model_name: str,
) -> None:
    """Save the test precision-recall curve."""
    precision, recall, _ = precision_recall_curve(
        y_true,
        probabilities,
    )
    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"{model_name} - Precision-Recall Curve")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "precision_recall_curve.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)


def assign_risk_band(probability: float) -> str:
    """Convert a probability into an educational risk band."""
    if probability < 0.25:
        return "Low"
    if probability < 0.50:
        return "Medium"
    if probability < 0.75:
        return "High"
    return "Critical"


def main() -> None:
    print("=" * 72)
    print("CAREPULSE AI - MODEL TRAINING")
    print("=" * 72)

    try:
        df = load_dataset()
    except (
        FileNotFoundError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = df[
        df[SPLIT_COLUMN].astype(str).str.lower() == "train"
    ].copy()
    test_df = df[
        df[SPLIT_COLUMN].astype(str).str.lower() == "test"
    ].copy()

    # -----------------------------------------------------
    # Remove identifier/control/target columns.
    # patient_id and admission_id are identifiers and should
    # not be learned by the model.
    # -----------------------------------------------------
    drop_columns = [
        column
        for column in NON_FEATURE_COLUMNS
        if column in df.columns
    ]

    print("\nDropping non-feature columns:")
    for column in drop_columns:
        print(f"  - {column}")

    X_full_train = train_df.drop(
        columns=drop_columns,
        errors="ignore",
    )
    y_full_train = train_df[TARGET_COLUMN].astype(int)

    X_test = test_df.drop(
        columns=drop_columns,
        errors="ignore",
    )
    y_test = test_df[TARGET_COLUMN].astype(int)

    # Training and test data must use the same raw features.
    if list(X_full_train.columns) != list(X_test.columns):
        train_only = sorted(
            set(X_full_train.columns)
            - set(X_test.columns)
        )
        test_only = sorted(
            set(X_test.columns)
            - set(X_full_train.columns)
        )
        raise ValueError(
            "Training and test feature columns do not match. "
            f"Train-only: {train_only}; "
            f"Test-only: {test_only}"
        )

    print(
        f"\nFinal ML input features: "
        f"{X_full_train.shape[1]}"
    )

    # Use part of the supplied training data for model and threshold selection.
    # The test set remains untouched until final evaluation.
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_full_train,
        y_full_train,
        test_size=0.20,
        stratify=y_full_train,
        random_state=RANDOM_STATE,
    )

    print(f"\nFull training rows: {len(X_full_train)}")
    print(f"Model-fit rows: {len(X_train)}")
    print(f"Validation rows: {len(X_validation)}")
    print(f"Final test rows: {len(X_test)}")

    preprocessor, numerical_columns, categorical_columns = (
        build_preprocessor(X_full_train)
    )
    print(f"\nNumerical features: {len(numerical_columns)}")
    print(f"Categorical features: {len(categorical_columns)}")

    validation_results: list[dict[str, Any]] = []
    validation_thresholds: dict[str, float] = {}

    print("\nTraining and comparing models...")

    for model_name, classifier in build_models().items():
        print(f"  - {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)

        validation_probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]
        best_threshold, best_validation_f1 = find_best_threshold(
            y_validation,
            validation_probabilities,
        )
        metrics = evaluate_probabilities(
            y_validation,
            validation_probabilities,
            best_threshold,
        )

        validation_results.append(
            {
                "model": model_name,
                "validation_roc_auc": metrics["roc_auc"],
                "validation_pr_auc": metrics["pr_auc"],
                "best_threshold": best_threshold,
                "validation_f1": best_validation_f1,
                "validation_precision": metrics["precision"],
                "validation_recall": metrics["recall"],
            }
        )
        validation_thresholds[model_name] = best_threshold

    comparison_df = pd.DataFrame(
        validation_results
    ).sort_values(
        by="validation_pr_auc",
        ascending=False,
    )

    print("\nValidation model comparison:")
    print(comparison_df.to_string(index=False))

    selected_model_name = str(comparison_df.iloc[0]["model"])
    selected_threshold = float(
        validation_thresholds[selected_model_name]
    )

    print(f"\nSelected model: {selected_model_name}")
    print(f"Selected threshold: {selected_threshold:.2f}")

    # Retrain the selected model on all 2,100 training rows.
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", build_models()[selected_model_name]),
        ]
    )
    final_pipeline.fit(X_full_train, y_full_train)

    test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= selected_threshold
    ).astype(int)
    test_metrics = evaluate_probabilities(
        y_test,
        test_probabilities,
        selected_threshold,
    )
    report = classification_report(
        y_test,
        test_predictions,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, test_predictions)

    print("\nFinal test metrics:")
    for metric_name, metric_value in test_metrics.items():
        decimals = 2 if metric_name == "threshold" else 4
        print(f"  {metric_name}: {metric_value:.{decimals}f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            digits=4,
            zero_division=0,
        )
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    # Save the exact raw feature names expected by the model.
    # predict.py can use this file to verify its input schema.
    with (OUTPUT_DIR / "model_input_columns.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            X_full_train.columns.tolist(),
            file,
            indent=2,
        )

    prediction_output = pd.DataFrame(
        {
            "admission_id": test_df[ID_COLUMN].values,
            "actual_readmitted_30d": y_test.values,
            "readmission_probability": np.round(
                test_probabilities,
                6,
            ),
            "predicted_readmitted_30d": test_predictions,
        }
    )
    prediction_output["risk_band"] = prediction_output[
        "readmission_probability"
    ].apply(assign_risk_band)
    prediction_output.sort_values(
        by="readmission_probability",
        ascending=False,
    ).to_csv(
        OUTPUT_DIR / "predictions_sample.csv",
        index=False,
    )

    metrics_output = {
        "selected_model": selected_model_name,
        "selection_metric": "validation_pr_auc",
        "selected_threshold": selected_threshold,
        "training_rows": int(len(X_full_train)),
        "test_rows": int(len(X_test)),
        "test_metrics": test_metrics,
        "test_confusion_matrix": matrix.tolist(),
        "test_classification_report": report,
        "important_note": (
            "Synthetic portfolio dataset only. "
            "Not a validated clinical model or medical device."
        ),
    }
    with (OUTPUT_DIR / "metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics_output, file, indent=2)

    joblib.dump(
        final_pipeline,
        OUTPUT_DIR / "carepulse_best_model.joblib",
    )
    save_confusion_matrix(
        y_test,
        test_predictions,
        selected_model_name,
    )
    save_precision_recall_curve(
        y_test,
        test_probabilities,
        selected_model_name,
    )

    print("\nSaved files:")
    for output_file in sorted(OUTPUT_DIR.iterdir()):
        print(f"  - {output_file.name}")

    print("\n" + "=" * 72)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 72)


if __name__ == "__main__":
    main()