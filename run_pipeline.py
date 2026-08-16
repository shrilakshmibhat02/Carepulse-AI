from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Order matters: every step uses outputs from the step before it.
PIPELINE_STEPS = [
    ("Data exploration", SRC_DIR / "explore_data.py"),
    ("Feature engineering", SRC_DIR / "feature_engineering.py"),
    ("Clinical indicators", SRC_DIR / "clinical_indicators.py"),
    ("Model training", SRC_DIR / "train_model.py"),
    ("Feature importance", SRC_DIR / "feature_importance.py"),
    ("Final prediction", SRC_DIR / "predict.py"),
]

EXPECTED_OUTPUTS = [
    PROJECT_ROOT / "data" / "generated_model_features.csv",
    PROJECT_ROOT / "data" / "generated_model_features_with_indicators.csv",
    OUTPUT_DIR / "carepulse_best_model.joblib",
    OUTPUT_DIR / "metrics.json",
    OUTPUT_DIR / "model_comparison.csv",
    OUTPUT_DIR / "model_input_columns.json",
    OUTPUT_DIR / "confusion_matrix.png",
    OUTPUT_DIR / "precision_recall_curve.png",
    OUTPUT_DIR / "feature_importance.csv",
    OUTPUT_DIR / "feature_importance.png",
    OUTPUT_DIR / "final_predictions_with_reasons.csv",
]


def print_header() -> None:
    print("=" * 76)
    print("CAREPULSE AI - END-TO-END PIPELINE")
    print("=" * 76)
    print(f"\nProject root: {PROJECT_ROOT}")
    print(f"Python executable: {sys.executable}")


def validate_pipeline_files() -> None:
    """
    Make sure all Python files required by the pipeline are available
    before starting.
    """
    missing_files = [
        str(script_path)
        for _, script_path in PIPELINE_STEPS
        if not script_path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "The following pipeline files are missing:\n"
            + "\n".join(f"  - {file}" for file in missing_files)
        )


def run_step(
    step_number: int,
    total_steps: int,
    step_name: str,
    script_path: Path,
) -> float:
    """
    Execute one project script using the same Python interpreter
    that launched run_pipeline.py.

    This means the active .venv is automatically reused.
    """
    print("\n" + "=" * 76)
    print(
        f"STEP {step_number}/{total_steps}: "
        f"{step_name.upper()}"
    )
    print("=" * 76)
    print(f"Running: {script_path.name}\n")

    start_time = time.perf_counter()

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
        ],
        cwd=PROJECT_ROOT,
        check=False,
    )

    elapsed = time.perf_counter() - start_time

    if result.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed with exit code "
            f"{result.returncode}."
        )

    print(
        f"\n✓ {step_name} completed "
        f"in {elapsed:.2f} seconds."
    )

    return elapsed


def verify_outputs() -> tuple[list[Path], list[Path]]:
    """
    Check whether the most important final artifacts were produced.
    """
    existing = []
    missing = []

    for output_path in EXPECTED_OUTPUTS:
        if output_path.exists():
            existing.append(output_path)
        else:
            missing.append(output_path)

    return existing, missing


def main() -> None:
    print_header()

    try:
        validate_pipeline_files()
    except FileNotFoundError as error:
        print(f"\nERROR:\n{error}")
        sys.exit(1)

    print("\nPipeline steps:")
    for index, (name, script) in enumerate(
        PIPELINE_STEPS,
        start=1,
    ):
        print(
            f"  {index}. {name} "
            f"({script.name})"
        )

    total_start = time.perf_counter()
    step_times: list[tuple[str, float]] = []

    try:
        total_steps = len(PIPELINE_STEPS)

        for index, (step_name, script_path) in enumerate(
            PIPELINE_STEPS,
            start=1,
        ):
            elapsed = run_step(
                index,
                total_steps,
                step_name,
                script_path,
            )
            step_times.append(
                (
                    step_name,
                    elapsed,
                )
            )

    except (
        RuntimeError,
        KeyboardInterrupt,
    ) as error:
        print("\n" + "=" * 76)
        print("PIPELINE STOPPED")
        print("=" * 76)

        if isinstance(error, KeyboardInterrupt):
            print("\nPipeline was stopped by the user.")
        else:
            print(f"\nERROR:\n{error}")

        print(
            "\nFix the error shown in the failed step, "
            "then run:"
        )
        print(
            "  python .\\run_pipeline.py"
        )

        sys.exit(1)

    total_elapsed = (
        time.perf_counter()
        - total_start
    )

    existing_outputs, missing_outputs = (
        verify_outputs()
    )

    print("\n" + "=" * 76)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 76)

    for step_name, elapsed in step_times:
        print(
            f"  ✓ {step_name:<24} "
            f"{elapsed:>8.2f} sec"
        )

    print(
        f"\nTotal pipeline time: "
        f"{total_elapsed:.2f} seconds"
    )

    print("\nGenerated/verified outputs:")
    for output_path in existing_outputs:
        print(
            f"  ✓ "
            f"{output_path.relative_to(PROJECT_ROOT)}"
        )

    if missing_outputs:
        print(
            "\nWarning: these expected outputs "
            "were not found:"
        )

        for output_path in missing_outputs:
            print(
                f"  - "
                f"{output_path.relative_to(PROJECT_ROOT)}"
            )

        print(
            "\nThe scripts completed, but review "
            "the missing outputs above."
        )
        sys.exit(1)

    print("\n" + "=" * 76)
    print("CAREPULSE AI PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 76)

    print(
        "\nFinal prediction file:"
    )
    print(
        OUTPUT_DIR
        / "final_predictions_with_reasons.csv"
    )

    print(
        "\nFeature-importance chart:"
    )
    print(
        OUTPUT_DIR
        / "feature_importance.png"
    )

    print(
        "\nModel evaluation:"
    )
    print(
        OUTPUT_DIR
        / "metrics.json"
    )

    print(
        "\nImportant: CarePulse AI currently uses "
        "synthetic portfolio data. The model and "
        "clinical indicators are not validated for "
        "real patient-care decisions."
    )


if __name__ == "__main__":
    main()