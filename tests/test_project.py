from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

ADMISSIONS_FILE = DATA_DIR / "admissions.csv"
VITALS_FILE = DATA_DIR / "vitals_labs_48h.csv"
GENERATED_FEATURES_FILE = DATA_DIR / "generated_model_features.csv"
CLINICAL_FEATURES_FILE = DATA_DIR / "generated_model_features_with_indicators.csv"

MODEL_FILE = OUTPUT_DIR / "carepulse_best_model.joblib"
METRICS_FILE = OUTPUT_DIR / "metrics.json"
MODEL_COLUMNS_FILE = OUTPUT_DIR / "model_input_columns.json"
PREDICTIONS_FILE = OUTPUT_DIR / "final_predictions_with_reasons.csv"
FEATURE_IMPORTANCE_FILE = OUTPUT_DIR / "feature_importance.csv"


class TestCarePulseProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.admissions = pd.read_csv(ADMISSIONS_FILE)
        cls.vitals = pd.read_csv(VITALS_FILE)
        cls.clinical_features = pd.read_csv(CLINICAL_FEATURES_FILE)
        cls.predictions = pd.read_csv(PREDICTIONS_FILE)
        cls.feature_importance = pd.read_csv(FEATURE_IMPORTANCE_FILE)

    def test_01_required_files_exist(self):
        required_files = [
            ADMISSIONS_FILE,
            VITALS_FILE,
            GENERATED_FEATURES_FILE,
            CLINICAL_FEATURES_FILE,
            MODEL_FILE,
            METRICS_FILE,
            MODEL_COLUMNS_FILE,
            PREDICTIONS_FILE,
            FEATURE_IMPORTANCE_FILE,
            OUTPUT_DIR / "confusion_matrix.png",
            OUTPUT_DIR / "precision_recall_curve.png",
            OUTPUT_DIR / "feature_importance.png",
        ]
        for file_path in required_files:
            with self.subTest(file=file_path.name):
                self.assertTrue(file_path.exists(), f"Missing file: {file_path}")

    def test_02_admissions_required_columns(self):
        required = {
            "admission_id",
            "patient_id",
            "data_split",
            "readmitted_30d",
        }
        missing = required - set(self.admissions.columns)
        self.assertFalse(missing, f"Missing admissions columns: {sorted(missing)}")

    def test_03_admission_ids_unique(self):
        self.assertFalse(
            self.admissions["admission_id"].duplicated().any(),
            "Duplicate admission_id values found.",
        )

    def test_04_train_and_test_splits_exist(self):
        splits = set(
            self.admissions["data_split"]
            .astype(str)
            .str.lower()
            .unique()
        )
        self.assertIn("train", splits)
        self.assertIn("test", splits)

    def test_05_target_is_binary(self):
        target = self.admissions["readmitted_30d"]
        self.assertFalse(target.isna().any())
        self.assertTrue(set(target.astype(int).unique()).issubset({0, 1}))

    def test_06_vitals_required_columns(self):
        required = {
            "admission_id",
            "hours_since_admission",
            "heart_rate_bpm",
            "systolic_bp_mmhg",
            "respiratory_rate_bpm",
            "temperature_c",
            "oxygen_saturation_pct",
            "creatinine_mg_dl",
            "lactate_mmol_l",
            "wbc_10e9_l",
        }
        missing = required - set(self.vitals.columns)
        self.assertFalse(missing, f"Missing vitals columns: {sorted(missing)}")

    def test_07_vitals_reference_valid_admissions(self):
        unknown = set(self.vitals["admission_id"]) - set(self.admissions["admission_id"])
        self.assertFalse(unknown, "Vitals contain unknown admission IDs.")

    def test_08_clinical_indicator_columns_exist(self):
        required = {
            "shock_index_latest",
            "qsofa_like_score",
            "oxygen_instability_score",
            "renal_risk_score",
            "infection_risk_score",
            "lab_missingness_index",
            "clinical_deterioration_score",
        }
        missing = required - set(self.clinical_features.columns)
        self.assertFalse(missing, f"Missing clinical indicators: {sorted(missing)}")

    def test_09_one_row_per_admission(self):
        self.assertFalse(
            self.clinical_features["admission_id"].duplicated().any()
        )
        self.assertEqual(
            len(self.clinical_features),
            len(self.admissions),
        )

    def test_10_model_loads(self):
        model = joblib.load(MODEL_FILE)
        self.assertTrue(hasattr(model, "predict_proba"))

    def test_11_model_input_columns_exclude_ids(self):
        with MODEL_COLUMNS_FILE.open("r", encoding="utf-8") as f:
            columns = json.load(f)

        forbidden = {
            "admission_id",
            "patient_id",
            "data_split",
            "readmitted_30d",
        }
        found = forbidden & set(columns)
        self.assertFalse(found, f"Non-feature columns found in model: {sorted(found)}")

    def test_12_model_columns_exist_in_current_dataset(self):
        with MODEL_COLUMNS_FILE.open("r", encoding="utf-8") as f:
            columns = json.load(f)

        missing = set(columns) - set(self.clinical_features.columns)
        self.assertFalse(missing, f"Model columns missing from dataset: {sorted(missing)}")

    def test_13_metrics_file_valid(self):
        with METRICS_FILE.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        self.assertIn("selected_model", metrics)
        self.assertIn("selected_threshold", metrics)
        self.assertIn("test_metrics", metrics)

        threshold = float(metrics["selected_threshold"])
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 1.0)

        for name in ["roc_auc", "pr_auc", "f1", "precision", "recall"]:
            value = float(metrics["test_metrics"][name])
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_14_prediction_columns_exist(self):
        required = {
            "admission_id",
            "readmission_probability",
            "predicted_readmitted_30d",
            "risk_band",
            "risk_reasons",
        }
        missing = required - set(self.predictions.columns)
        self.assertFalse(missing, f"Missing prediction columns: {sorted(missing)}")

    def test_15_prediction_probabilities_valid(self):
        probabilities = self.predictions["readmission_probability"]
        self.assertFalse(probabilities.isna().any())
        self.assertTrue(probabilities.between(0.0, 1.0, inclusive="both").all())

    def test_16_prediction_classes_binary(self):
        values = set(
            self.predictions["predicted_readmitted_30d"]
            .astype(int)
            .unique()
        )
        self.assertTrue(values.issubset({0, 1}))

    def test_17_risk_bands_valid(self):
        valid = {"Low", "Medium", "High", "Critical"}
        actual = set(self.predictions["risk_band"].dropna().unique())
        self.assertFalse(actual - valid)

    def test_18_prediction_count_matches_test_split(self):
        expected = (
            self.admissions["data_split"]
            .astype(str)
            .str.lower()
            .eq("test")
            .sum()
        )
        self.assertEqual(len(self.predictions), int(expected))

    def test_19_feature_importance_columns_exist(self):
        required = {
            "rank",
            "feature",
            "importance_mean",
            "importance_std",
        }
        missing = required - set(self.feature_importance.columns)
        self.assertFalse(missing, f"Missing feature importance columns: {sorted(missing)}")

    def test_20_feature_importance_not_empty(self):
        self.assertGreater(len(self.feature_importance), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)