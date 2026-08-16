from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = Path(r"C:\CarePulse_Project\data\model_features.csv")


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_FILE}\n\n"
            "Copy model_features.csv into the data folder."
        )

    df = pd.read_csv(DATA_FILE)

    print("=" * 60)
    print("CAREPULSE AI — DATASET CHECK")
    print("=" * 60)

    print(f"\nDataset location: {DATA_FILE}")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of rows: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")

    print("\nFirst five rows:")
    print(df.head().to_string())

    required_columns = {
        "admission_id",
        "data_split",
        "readmitted_30d",
    }

    missing_required = required_columns - set(df.columns)

    if missing_required:
        raise ValueError(
            f"Required columns are missing: {sorted(missing_required)}"
        )

    print("\nTrain and test split:")
    print(df["data_split"].value_counts())

    print("\nReadmission target counts:")
    print(df["readmitted_30d"].value_counts())

    print("\nReadmission target percentages:")
    percentages = (
        df["readmitted_30d"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )
    print(percentages)

    missing_values = df.isna().sum()
    missing_values = missing_values[missing_values > 0].sort_values(
        ascending=False
    )

    print("\nColumns containing missing values:")
    if missing_values.empty:
        print("No missing values found.")
    else:
        print(missing_values.head(20))

    print("\nDataset verification completed successfully.")


if __name__ == "__main__":
    main()