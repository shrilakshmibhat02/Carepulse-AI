from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from risk_reasoner import reasons_as_text


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "generated_model_features_with_indicators.csv"
)
MODEL_FILE = PROJECT_ROOT / "outputs" / "carepulse_best_model.joblib"
METRICS_FILE = PROJECT_ROOT / "outputs" / "metrics.json"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "final_predictions_with_reasons.csv"

ID_COLUMN = "admission_id"
SPLIT_COLUMN = "data_split"
TARGET_COLUMN = "readmitted_30d"


def assign_risk_band(probability: float) -> str:
    """
    Convert model probability into a simple portfolio risk band.

    These thresholds are for this educational project only.
    They are not clinically validated thresholds.
    """
    if probability < 0.25:
        return "Low"
    if probability < 0.50:
        return "Medium"
    if probability < 0.75:
        return "High"
    return "Critical"


def load_threshold() -> float:
    """
    Load the selected threshold saved by train_model.py.

    If metrics.json is unavailable or invalid, use 0.50.
    """
    if not METRICS_FILE.exists():
        print("Warning: metrics.json not found. Using threshold 0.50.")
        return 0.50

    try:
        with METRICS_FILE.open("r", encoding="utf-8") as file:
            metrics = json.load(file)

        threshold = metrics.get("selected_threshold", 0.50)
        return float(threshold)

    except (json.JSONDecodeError, TypeError, ValueError):
        print("Warning: Could not read selected threshold. Using 0.50.")
        return 0.50


def validate_required_files() -> None:
    """
    Check that the dataset and trained model are available.
    """
    missing_files = []

    if not DATA_FILE.exists():
        missing_files.append(str(DATA_FILE))

    if not MODEL_FILE.exists():
        missing_files.append(str(MODEL_FILE))

    if missing_files:
        message = "\n".join(
            f"- {file_path}" for file_path in missing_files
        )
        raise FileNotFoundError(
            "Required file(s) not found:\n"
            f"{message}\n\n"
            "Run train_model.py first and make sure "
            "model_features.csv is inside the data folder."
        )


def main() -> None:
    print("=" * 72)
    print("CAREPULSE AI - PATIENT RISK PREDICTION")
    print("=" * 72)

    try:
        validate_required_files()
    except FileNotFoundError as error:
        print(f"\nERROR:\n{error}")
        sys.exit(1)

    # -----------------------------------------------------
    # 1. Load data
    # -----------------------------------------------------
    print("\nLoading dataset...")
    df = pd.read_csv(DATA_FILE)

    required_columns = {
        ID_COLUMN,
        SPLIT_COLUMN,
        TARGET_COLUMN,
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        print(
            "\nERROR: Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )
        sys.exit(1)

    # Use the untouched test rows for the prediction report.
    test_df = df[
        df[SPLIT_COLUMN]
        .astype(str)
        .str.lower()
        .eq("test")
    ].copy()

    if test_df.empty:
        print("\nERROR: No test rows were found.")
        sys.exit(1)

    # -----------------------------------------------------
    # 2. Load trained model and threshold
    # -----------------------------------------------------
    print("Loading trained model...")

    try:
        model = joblib.load(MODEL_FILE)
    except Exception as error:
        print(f"\nERROR: Could not load trained model:\n{error}")
        sys.exit(1)

    threshold = load_threshold()

    print(f"Prediction threshold: {threshold:.2f}")

    # -----------------------------------------------------
    # 3. Prepare model input
    # -----------------------------------------------------
    feature_columns_to_drop = [
    "admission_id",
    "patient_id",
    "data_split",
    "readmitted_30d",
]

    X_test = test_df.drop(
        columns=feature_columns_to_drop
    )

    # -----------------------------------------------------
    # 4. Generate probability and class predictions
    # -----------------------------------------------------
    print("Generating predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]

    predicted_classes = (
        probabilities >= threshold
    ).astype(int)

    # -----------------------------------------------------
    # 5. Build final output
    # -----------------------------------------------------
    result = test_df.copy()

    result["readmission_probability"] = probabilities.round(6)
    result["predicted_readmitted_30d"] = predicted_classes

    result["risk_band"] = result[
        "readmission_probability"
    ].apply(assign_risk_band)

    result["risk_reasons"] = result.apply(
        reasons_as_text,
        axis=1,
    )

    # Keep the most useful fields first.
    first_columns = [
        ID_COLUMN,
        TARGET_COLUMN,
        "readmission_probability",
        "predicted_readmitted_30d",
        "risk_band",
        "risk_reasons",
    ]

    remaining_columns = [
        column
        for column in result.columns
        if column not in first_columns
    ]

    result = result[
        first_columns + remaining_columns
    ]

    result = result.sort_values(
        by="readmission_probability",
        ascending=False,
    )

    # -----------------------------------------------------
    # 6. Save predictions
    # -----------------------------------------------------
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # -----------------------------------------------------
    # 7. Display a short summary
    # -----------------------------------------------------
    print("\nPrediction summary:")
    print(
        result["risk_band"]
        .value_counts()
        .reindex(
            ["Low", "Medium", "High", "Critical"],
            fill_value=0,
        )
        .to_string()
    )

    print("\nTop 10 highest-risk admissions:")
    print(
        result[
            [
                ID_COLUMN,
                TARGET_COLUMN,
                "readmission_probability",
                "risk_band",
                "risk_reasons",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print(
        f"\nSaved final predictions to:\n{OUTPUT_FILE}"
    )

    print("\n" + "=" * 72)
    print("PREDICTION COMPLETED SUCCESSFULLY")
    print("=" * 72)

    print(
        "\nImportant: CarePulse AI is a synthetic-data "
        "portfolio prototype only. The risk bands and "
        "reason rules are not clinically validated."
    )


if __name__ == "__main__":
    main()