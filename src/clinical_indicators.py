from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "generated_model_features.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "generated_model_features_with_indicators.csv"
)


# ---------------------------------------------------------
# Column aliases
# ---------------------------------------------------------
# The earlier feature_engineering.py may have created
# temperature_c_* instead of temperature_*.
# This map makes this clinical file work with either version.
COLUMN_ALIASES = {
    "temperature_c_latest": "temperature_latest",
    "temperature_c_mean": "temperature_mean",
    "temperature_c_min": "temperature_min",
    "temperature_c_max": "temperature_max",
    "temperature_c_std": "temperature_std",
    "temperature_c_slope_per_hour": "temperature_slope_per_hour",
    "temperature_c_missing_rate": "temperature_missing_rate",
}


REQUIRED_COLUMNS = [
    "admission_id",
    "primary_diagnosis",
    "chronic_kidney_disease",
    "heart_rate_latest",
    "systolic_bp_latest",
    "respiratory_rate_latest",
    "temperature_max",
    "oxygen_saturation_min",
    "oxygen_saturation_std",
    "oxygen_saturation_slope_per_hour",
    "creatinine_latest",
    "creatinine_slope_per_hour",
    "lactate_max",
    "wbc_max",
    "creatinine_missing_rate",
    "lactate_missing_rate",
    "wbc_missing_rate",
    "sodium_missing_rate",
    "haemoglobin_missing_rate",
    "altered_mental_status_latest",
]


def validate_input_file() -> None:
    """Check whether feature_engineering.py produced its output."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}\n\n"
            "Run feature_engineering.py first."
        )


def normalize_column_names(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize older feature names to the names expected
    by the clinical-indicator logic.

    Example:
        temperature_c_max -> temperature_max
    """
    result = dataframe.copy()

    rename_map = {}

    for old_name, new_name in COLUMN_ALIASES.items():
        if (
            old_name in result.columns
            and new_name not in result.columns
        ):
            rename_map[old_name] = new_name

    if rename_map:
        print("\nNormalizing feature names:")

        for old_name, new_name in rename_map.items():
            print(f"  {old_name} -> {new_name}")

        result = result.rename(
            columns=rename_map
        )

    return result


def validate_columns(
    dataframe: pd.DataFrame,
) -> None:
    """Check that all required feature columns are available."""
    missing_columns = (
        set(REQUIRED_COLUMNS)
        - set(dataframe.columns)
    )

    if missing_columns:
        print("\nAvailable temperature columns:")
        temperature_columns = [
            column
            for column in dataframe.columns
            if "temperature" in column.lower()
        ]

        if temperature_columns:
            for column in temperature_columns:
                print(f"  - {column}")
        else:
            print("  No temperature columns found.")

        raise ValueError(
            "The generated feature file is missing "
            "required columns:\n"
            f"{sorted(missing_columns)}"
        )


def calculate_shock_index(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Educational shock-index style feature:
        heart rate / systolic blood pressure
    """
    systolic_bp = dataframe[
        "systolic_bp_latest"
    ].replace(0, np.nan)

    return (
        dataframe["heart_rate_latest"]
        / systolic_bp
    )


def calculate_qsofa_like_score(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Educational qSOFA-like feature.

    One point each for:
    - respiratory rate >= 22
    - systolic BP <= 100
    - altered mental status = 1
    """
    respiratory_point = (
        dataframe["respiratory_rate_latest"]
        >= 22
    ).astype(int)

    blood_pressure_point = (
        dataframe["systolic_bp_latest"]
        <= 100
    ).astype(int)

    mental_status_point = (
        dataframe["altered_mental_status_latest"]
        == 1
    ).astype(int)

    return (
        respiratory_point
        + blood_pressure_point
        + mental_status_point
    )


def calculate_oxygen_instability_score(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Synthetic oxygen-instability score.

    One point each for:
    - oxygen saturation minimum < 92
    - oxygen slope < -0.04 per hour
    - oxygen standard deviation > 1.8
    """
    low_oxygen = (
        dataframe["oxygen_saturation_min"]
        < 92
    ).astype(int)

    downward_trend = (
        dataframe[
            "oxygen_saturation_slope_per_hour"
        ]
        < -0.04
    ).astype(int)

    high_variability = (
        dataframe["oxygen_saturation_std"]
        > 1.8
    ).astype(int)

    return (
        low_oxygen
        + downward_trend
        + high_variability
    )


def calculate_renal_risk_score(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Synthetic renal-risk score.

    One point each for:
    - chronic kidney disease
    - latest creatinine > 1.5
    - creatinine slope > 0.015 per hour
    """
    ckd_point = (
        dataframe["chronic_kidney_disease"]
        == 1
    ).astype(int)

    creatinine_point = (
        dataframe["creatinine_latest"]
        > 1.5
    ).astype(int)

    creatinine_trend_point = (
        dataframe[
            "creatinine_slope_per_hour"
        ]
        > 0.015
    ).astype(int)

    return (
        ckd_point
        + creatinine_point
        + creatinine_trend_point
    )


def calculate_infection_risk_score(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Synthetic infection-risk score.

    One point each for:
    - temperature max >= 38 C
    - WBC max >= 12
    - lactate max >= 2
    - primary diagnosis = Sepsis or Pneumonia
    """
    fever_point = (
        dataframe["temperature_max"]
        >= 38.0
    ).astype(int)

    wbc_point = (
        dataframe["wbc_max"]
        >= 12.0
    ).astype(int)

    lactate_point = (
        dataframe["lactate_max"]
        >= 2.0
    ).astype(int)

    diagnosis_point = (
        dataframe[
            "primary_diagnosis"
        ].isin(
            [
                "Sepsis",
                "Pneumonia",
            ]
        )
    ).astype(int)

    return (
        fever_point
        + wbc_point
        + lactate_point
        + diagnosis_point
    )


def calculate_lab_missingness_index(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Average missingness across the major lab features.
    """
    lab_missingness_columns = [
        "creatinine_missing_rate",
        "lactate_missing_rate",
        "wbc_missing_rate",
        "sodium_missing_rate",
        "haemoglobin_missing_rate",
    ]

    return dataframe[
        lab_missingness_columns
    ].mean(axis=1)


def calculate_deterioration_score(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """
    Synthetic composite deterioration score.

    Portfolio feature only; not a validated medical score.
    """
    shock_flag = (
        dataframe["shock_index_latest"]
        > 0.90
    ).astype(int)

    score = (
        2.0
        * dataframe["qsofa_like_score"]
        + 1.5
        * dataframe["oxygen_instability_score"]
        + 1.2
        * dataframe["renal_risk_score"]
        + 1.0
        * dataframe["infection_risk_score"]
        + 2.0
        * shock_flag
    )

    return score.round(2)


def add_clinical_indicators(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Add all CarePulse clinical-indicator features."""
    result = dataframe.copy()

    result["shock_index_latest"] = (
        calculate_shock_index(
            result
        ).round(4)
    )

    result["qsofa_like_score"] = (
        calculate_qsofa_like_score(
            result
        )
    )

    result[
        "oxygen_instability_score"
    ] = calculate_oxygen_instability_score(
        result
    )

    result["renal_risk_score"] = (
        calculate_renal_risk_score(
            result
        )
    )

    result[
        "infection_risk_score"
    ] = calculate_infection_risk_score(
        result
    )

    result[
        "lab_missingness_index"
    ] = calculate_lab_missingness_index(
        result
    ).round(4)

    result[
        "clinical_deterioration_score"
    ] = calculate_deterioration_score(
        result
    )

    return result


def print_summary(
    dataframe: pd.DataFrame,
) -> None:
    """Display a short summary of the created indicators."""
    print("\n" + "=" * 72)
    print("CLINICAL INDICATORS SUMMARY")
    print("=" * 72)

    indicator_columns = [
        "shock_index_latest",
        "qsofa_like_score",
        "oxygen_instability_score",
        "renal_risk_score",
        "infection_risk_score",
        "lab_missingness_index",
        "clinical_deterioration_score",
    ]

    print(
        dataframe[
            indicator_columns
        ]
        .describe()
        .transpose()
        .to_string()
    )

    print(
        "\nTop 10 admissions by "
        "clinical deterioration score:"
    )

    display_columns = [
        "admission_id",
        "primary_diagnosis",
        "clinical_deterioration_score",
        "qsofa_like_score",
        "oxygen_instability_score",
        "renal_risk_score",
        "infection_risk_score",
    ]

    print(
        dataframe[
            display_columns
        ]
        .sort_values(
            "clinical_deterioration_score",
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )


def main() -> None:
    print("=" * 72)
    print("CAREPULSE AI - CLINICAL INDICATORS")
    print("=" * 72)

    try:
        validate_input_file()

        print(
            f"\nLoading generated features:\n"
            f"{INPUT_FILE}"
        )

        dataframe = pd.read_csv(
            INPUT_FILE
        )

        print(
            f"\nInput shape before normalization: "
            f"{dataframe.shape}"
        )

        # Important fix:
        # supports both temperature_c_* and temperature_* names.
        dataframe = normalize_column_names(
            dataframe
        )

        validate_columns(
            dataframe
        )

        print(
            "\nAll required columns are available."
        )

        result = add_clinical_indicators(
            dataframe
        )

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.to_csv(
            OUTPUT_FILE,
            index=False,
        )

        print_summary(
            result
        )

        print(
            f"\nSaved clinical feature dataset to:\n"
            f"{OUTPUT_FILE}"
        )

        print("\n" + "=" * 72)
        print(
            "CLINICAL INDICATORS "
            "COMPLETED SUCCESSFULLY"
        )
        print("=" * 72)

        print(
            "\nImportant: these indicators are "
            "synthetic portfolio features only. "
            "They are not clinically validated "
            "and must not be used for real "
            "patient-care decisions."
        )

    except (
        FileNotFoundError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        print(
            f"\nERROR:\n{error}"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()