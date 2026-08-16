from __future__ import annotations

from typing import Any

import pandas as pd


def _get_value(patient: Any, column: str, default=None):
    """
    Safely read a value from a pandas Series, dict, or similar object.
    """
    if isinstance(patient, pd.Series):
        return patient.get(column, default)

    if isinstance(patient, dict):
        return patient.get(column, default)

    try:
        return patient[column]
    except (KeyError, TypeError, IndexError):
        return default


def _is_number(value: Any) -> bool:
    """
    Check whether a value can be safely treated as a number.
    """
    if value is None:
        return False

    try:
        return not pd.isna(value)
    except TypeError:
        return False


def generate_risk_reasons(patient: Any) -> list[str]:
    """
    Generate simple human-readable risk reasons for one patient/admission.

    Important:
    These rules are for the CarePulse AI portfolio project only.
    They are not clinically validated rules and must not be used
    for real patient-care decisions.
    """
    reasons: list[str] = []

    prior_admissions = _get_value(
        patient,
        "prior_admissions_12m",
    )
    if _is_number(prior_admissions) and float(prior_admissions) >= 3:
        reasons.append(
            "Multiple previous hospital admissions"
        )

    comorbidity_count = _get_value(
        patient,
        "comorbidity_count",
    )
    if _is_number(comorbidity_count) and float(comorbidity_count) >= 4:
        reasons.append(
            "High comorbidity burden"
        )

    oxygen_min = _get_value(
        patient,
        "oxygen_saturation_min",
    )
    if _is_number(oxygen_min) and float(oxygen_min) < 92:
        reasons.append(
            "Low oxygen episode"
        )

    creatinine_latest = _get_value(
        patient,
        "creatinine_latest",
    )
    if (
        _is_number(creatinine_latest)
        and float(creatinine_latest) > 1.5
    ):
        reasons.append(
            "Elevated creatinine"
        )

    lactate_max = _get_value(
        patient,
        "lactate_max",
    )
    if _is_number(lactate_max) and float(lactate_max) > 2.0:
        reasons.append(
            "Elevated lactate"
        )

    deterioration_score = _get_value(
        patient,
        "clinical_deterioration_score",
    )
    if (
        _is_number(deterioration_score)
        and float(deterioration_score) >= 7
    ):
        reasons.append(
            "High clinical deterioration score"
        )

    qsofa_score = _get_value(
        patient,
        "qsofa_like_score",
    )
    if _is_number(qsofa_score) and float(qsofa_score) >= 2:
        reasons.append(
            "High qSOFA-like risk indicator"
        )

    shock_index = _get_value(
        patient,
        "shock_index_latest",
    )
    if _is_number(shock_index) and float(shock_index) > 0.9:
        reasons.append(
            "Elevated shock-index indicator"
        )

    renal_risk = _get_value(
        patient,
        "renal_risk_score",
    )
    if _is_number(renal_risk) and float(renal_risk) >= 2:
        reasons.append(
            "Elevated renal-risk indicators"
        )

    infection_risk = _get_value(
        patient,
        "infection_risk_score",
    )
    if _is_number(infection_risk) and float(infection_risk) >= 3:
        reasons.append(
            "Elevated infection-risk indicators"
        )

    if not reasons:
        reasons.append(
            "No major rule-based risk indicator identified"
        )

    return reasons


def reasons_as_text(patient: Any) -> str:
    """
    Return all reasons as a single text string.
    Useful when saving results to CSV.
    """
    return "; ".join(generate_risk_reasons(patient))


def add_risk_reasons(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add a risk_reasons column to an existing DataFrame.

    The original DataFrame is not modified.
    """
    result = dataframe.copy()

    result["risk_reasons"] = result.apply(
        reasons_as_text,
        axis=1,
    )

    return result


def demo() -> None:
    """
    Small example to verify the file is working.
    """
    example_patient = {
        "prior_admissions_12m": 4,
        "comorbidity_count": 5,
        "oxygen_saturation_min": 89,
        "creatinine_latest": 1.8,
        "lactate_max": 2.7,
        "clinical_deterioration_score": 8,
        "qsofa_like_score": 2,
        "shock_index_latest": 0.95,
        "renal_risk_score": 2,
        "infection_risk_score": 3,
    }

    print("CarePulse AI - Example Risk Reasons")
    print("-" * 45)

    for reason in generate_risk_reasons(
        example_patient
    ):
        print(f"- {reason}")


if __name__ == "__main__":
    demo()