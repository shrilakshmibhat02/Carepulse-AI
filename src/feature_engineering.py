from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ADMISSIONS_FILE = PROJECT_ROOT / "data" / "admissions.csv"
VITALS_FILE = PROJECT_ROOT / "data" / "vitals_labs_48h.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "generated_model_features.csv"

ID_COLUMN = "admission_id"
TIME_COLUMN = "hours_since_admission"

MEASUREMENT_COLUMNS = [
    "heart_rate_bpm",
    "systolic_bp_mmhg",
    "respiratory_rate_bpm",
    "temperature_c",
    "oxygen_saturation_pct",
    "creatinine_mg_dl",
    "lactate_mmol_l",
    "wbc_10e9_l",
    "sodium_mmol_l",
    "haemoglobin_g_dl",
]

BINARY_TIME_SERIES_COLUMNS = [
    "altered_mental_status",
]


def validate_files() -> None:
    missing = []

    if not ADMISSIONS_FILE.exists():
        missing.append(str(ADMISSIONS_FILE))

    if not VITALS_FILE.exists():
        missing.append(str(VITALS_FILE))

    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n"
            + "\n".join(f"- {item}" for item in missing)
        )


def validate_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    dataframe_name: str,
) -> None:
    missing = set(required_columns) - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"{dataframe_name} is missing columns: "
            f"{sorted(missing)}"
        )


def latest_non_missing(
    group: pd.DataFrame,
    column: str,
):
    valid = group[[TIME_COLUMN, column]].dropna(subset=[column])

    if valid.empty:
        return np.nan

    valid = valid.sort_values(TIME_COLUMN)
    return valid.iloc[-1][column]


def calculate_slope(
    group: pd.DataFrame,
    column: str,
) -> float:
    valid = group[[TIME_COLUMN, column]].dropna()

    if len(valid) < 2:
        return np.nan

    x = valid[TIME_COLUMN].to_numpy(dtype=float)
    y = valid[column].to_numpy(dtype=float)

    if np.all(x == x[0]):
        return np.nan

    return float(np.polyfit(x, y, 1)[0])


def feature_prefix(column: str) -> str:
    return (
        column
        .replace("_bpm", "")
        .replace("_mmhg", "")
        .replace("_pct", "")
        .replace("_mg_dl", "")
        .replace("_mmol_l", "")
        .replace("_10e9_l", "")
        .replace("_g_dl", "")
    )


def calculate_measurement_features(
    group: pd.DataFrame,
    column: str,
) -> dict[str, float]:
    values = group[column]
    prefix = feature_prefix(column)

    return {
        f"{prefix}_latest": latest_non_missing(group, column),
        f"{prefix}_mean": values.mean(),
        f"{prefix}_min": values.min(),
        f"{prefix}_max": values.max(),
        f"{prefix}_std": values.std(ddof=0),
        f"{prefix}_slope_per_hour": calculate_slope(group, column),
        f"{prefix}_missing_rate": float(values.isna().mean()),
    }


def build_time_series_features(
    vitals_df: pd.DataFrame,
) -> pd.DataFrame:
    feature_rows = []

    grouped = vitals_df.groupby(ID_COLUMN, sort=False)

    print(
        f"Creating 48-hour features for {grouped.ngroups} admissions..."
    )

    for admission_id, group in grouped:
        group = group.sort_values(TIME_COLUMN)

        row = {ID_COLUMN: admission_id}

        for column in MEASUREMENT_COLUMNS:
            row.update(
                calculate_measurement_features(
                    group,
                    column,
                )
            )

        for column in BINARY_TIME_SERIES_COLUMNS:
            row[f"{column}_latest"] = latest_non_missing(
                group,
                column,
            )
            row[f"{column}_missing_rate"] = float(
                group[column].isna().mean()
            )

        feature_rows.append(row)

    return pd.DataFrame(feature_rows)


def build_model_features(
    admissions_df: pd.DataFrame,
    vitals_df: pd.DataFrame,
) -> pd.DataFrame:
    time_series_features = build_time_series_features(vitals_df)

    return admissions_df.merge(
        time_series_features,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )


def print_summary(
    dataframe: pd.DataFrame,
) -> None:
    print("\n" + "=" * 72)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 72)

    print(f"Rows: {dataframe.shape[0]}")
    print(f"Columns: {dataframe.shape[1]}")
    print(
        "Duplicate admission IDs:",
        dataframe[ID_COLUMN].duplicated().sum(),
    )

    missing = (
        dataframe.isna()
        .sum()
        .sort_values(ascending=False)
    )
    missing = missing[missing > 0]

    print("\nTop columns with missing values:")
    if missing.empty:
        print("No missing values found.")
    else:
        print(missing.head(15).to_string())

    if "readmitted_30d" in dataframe.columns:
        print("\nTarget distribution:")
        print(
            dataframe["readmitted_30d"]
            .value_counts(dropna=False)
            .to_string()
        )

    if "data_split" in dataframe.columns:
        print("\nData split:")
        print(
            dataframe["data_split"]
            .value_counts(dropna=False)
            .to_string()
        )


def main() -> None:
    print("=" * 72)
    print("CAREPULSE AI - FEATURE ENGINEERING")
    print("=" * 72)

    try:
        validate_files()

        print(f"\nLoading admissions:\n{ADMISSIONS_FILE}")
        admissions_df = pd.read_csv(ADMISSIONS_FILE)

        print(f"\nLoading vitals/labs:\n{VITALS_FILE}")
        vitals_df = pd.read_csv(VITALS_FILE)

        validate_columns(
            admissions_df,
            [
                ID_COLUMN,
                "patient_id",
                "data_split",
                "readmitted_30d",
            ],
            "admissions.csv",
        )

        validate_columns(
            vitals_df,
            [
                ID_COLUMN,
                TIME_COLUMN,
                *MEASUREMENT_COLUMNS,
                *BINARY_TIME_SERIES_COLUMNS,
            ],
            "vitals_labs_48h.csv",
        )

        print(f"\nAdmissions shape: {admissions_df.shape}")
        print(f"Vitals/labs shape: {vitals_df.shape}")

        generated_df = build_model_features(
            admissions_df,
            vitals_df,
        )

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        generated_df.to_csv(
            OUTPUT_FILE,
            index=False,
        )

        print_summary(generated_df)

        print(
            f"\nSaved generated features to:\n{OUTPUT_FILE}"
        )

        print(
            "\nNext step: add clinical indicators such as "
            "shock index, qSOFA-like score, oxygen instability, "
            "renal risk, infection risk, and deterioration score."
        )

        print("\n" + "=" * 72)
        print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
        print("=" * 72)

    except (
        FileNotFoundError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        print(f"\nERROR:\n{error}")
        sys.exit(1)


if __name__ == "__main__":
    main()