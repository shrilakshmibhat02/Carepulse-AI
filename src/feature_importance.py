from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "generated_model_features_with_indicators.csv"
MODEL_FILE = PROJECT_ROOT / "outputs" / "carepulse_best_model.joblib"
MODEL_COLUMNS_FILE = PROJECT_ROOT / "outputs" / "model_input_columns.json"

OUTPUT_CSV = PROJECT_ROOT / "outputs" / "feature_importance.csv"
OUTPUT_PNG = PROJECT_ROOT / "outputs" / "feature_importance.png"

ID_COLUMN = "admission_id"
TARGET_COLUMN = "readmitted_30d"
SPLIT_COLUMN = "data_split"

NON_FEATURE_COLUMNS = [
    "admission_id",
    "patient_id",
    "data_split",
    "readmitted_30d",
]

RANDOM_STATE = 42


def validate_files() -> None:
    missing = []

    if not DATA_FILE.exists():
        missing.append(str(DATA_FILE))

    if not MODEL_FILE.exists():
        missing.append(str(MODEL_FILE))

    if missing:
        raise FileNotFoundError(
            "Required file(s) not found:\n"
            + "\n".join(f"- {item}" for item in missing)
            + "\n\nRun clinical_indicators.py and train_model.py first."
        )


def load_expected_feature_columns() -> list[str] | None:
    if not MODEL_COLUMNS_FILE.exists():
        return None

    try:
        with MODEL_COLUMNS_FILE.open("r", encoding="utf-8") as file:
            columns = json.load(file)

        if isinstance(columns, list):
            return [str(column) for column in columns]

    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    return None


def prepare_test_data(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    required_columns = {
        ID_COLUMN,
        TARGET_COLUMN,
        SPLIT_COLUMN,
    }

    missing_required = required_columns - set(dataframe.columns)

    if missing_required:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing_required)}"
        )

    test_df = dataframe[
        dataframe[SPLIT_COLUMN]
        .astype(str)
        .str.lower()
        .eq("test")
    ].copy()

    if test_df.empty:
        raise ValueError("No test rows were found in the dataset.")

    drop_columns = [
        column
        for column in NON_FEATURE_COLUMNS
        if column in test_df.columns
    ]

    X_test = test_df.drop(
        columns=drop_columns,
        errors="ignore",
    )

    y_test = test_df[TARGET_COLUMN].astype(int)

    expected_columns = load_expected_feature_columns()

    if expected_columns is not None:
        missing_model_columns = sorted(
            set(expected_columns) - set(X_test.columns)
        )

        if missing_model_columns:
            raise ValueError(
                "The feature dataset is missing columns used during model training:\n"
                f"{missing_model_columns}"
            )

        X_test = X_test[expected_columns]

    return X_test, y_test


def calculate_feature_importance(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    print("\nCalculating permutation feature importance...")
    print(
        "This may take a little time because each feature "
        "is shuffled repeatedly."
    )

    result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["rank"] = importance_df.index + 1

    return importance_df[
        [
            "rank",
            "feature",
            "importance_mean",
            "importance_std",
        ]
    ]


def save_feature_importance_chart(
    importance_df: pd.DataFrame,
) -> None:
    top_features = (
        importance_df
        .head(15)
        .sort_values(
            by="importance_mean",
            ascending=True,
        )
    )

    figure, axis = plt.subplots(figsize=(10, 7))

    axis.barh(
        top_features["feature"],
        top_features["importance_mean"],
    )

    axis.set_xlabel(
        "Permutation Importance (decrease in average precision)"
    )
    axis.set_ylabel("Feature")
    axis.set_title(
        "CarePulse AI - Top 15 Feature Importances"
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_PNG,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    print("=" * 72)
    print("CAREPULSE AI - FEATURE IMPORTANCE")
    print("=" * 72)

    try:
        validate_files()

        print(f"\nLoading dataset:\n{DATA_FILE}")
        dataframe = pd.read_csv(DATA_FILE)

        print(f"\nLoading trained model:\n{MODEL_FILE}")
        model = joblib.load(MODEL_FILE)

        X_test, y_test = prepare_test_data(dataframe)

        print(f"\nTest rows: {len(X_test)}")
        print(f"Model input features: {X_test.shape[1]}")

        importance_df = calculate_feature_importance(
            model,
            X_test,
            y_test,
        )

        OUTPUT_CSV.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        importance_df.to_csv(
            OUTPUT_CSV,
            index=False,
        )

        save_feature_importance_chart(
            importance_df
        )

        print("\nTop 15 most important features:")
        print(
            importance_df
            .head(15)
            .to_string(index=False)
        )

        print(
            f"\nSaved feature importance table to:\n{OUTPUT_CSV}"
        )
        print(
            f"\nSaved feature importance chart to:\n{OUTPUT_PNG}"
        )

        print(
            "\nInterpretation: a larger positive importance means "
            "that shuffling that feature reduced model performance more, "
            "so the feature was more useful to the trained model."
        )

        print(
            "\nImportant: feature importance does not prove "
            "causation or clinical significance."
        )

        print("\n" + "=" * 72)
        print("FEATURE IMPORTANCE COMPLETED SUCCESSFULLY")
        print("=" * 72)

    except (
        FileNotFoundError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        print(f"\nERROR:\n{error}")
        sys.exit(1)

    except Exception as error:
        print(f"\nUNEXPECTED ERROR:\n{error}")
        sys.exit(1)


if __name__ == "__main__":
    main()