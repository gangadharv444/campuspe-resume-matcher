from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.features import PairFeatureBuilder
from src.predict import _explanation, _load_model, extract_resume_pdf, predict


RESUME = (
    "PROFILE\nData engineer with Python and SQL experience\n\n"
    "SKILLS\nPython; SQL; pandas; TensorFlow\n\n"
    "EXPERIENCE\n5 years as a data engineer\n\n"
    "EDUCATION\nBachelor's degree in computer science"
)

JOB_DESCRIPTION = (
    "Data Engineer\n"
    "Role family: data and machine learning\n"
    "Minimum experience: 4 years.\n"
    "Required skills: Python, SQL and pandas.\n"
    "Preferred skills: TensorFlow.\n"
    "Education: bachelor's degree required."
)


class PredictionTests(unittest.TestCase):
    def test_normal_prediction_includes_assessments_and_explanation(self) -> None:
        result = predict(RESUME, JOB_DESCRIPTION)
        self.assertIn(result["suitability"], {"Suitable", "Partially Suitable", "Unsuitable"})
        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 100)
        self.assertIn("raw_score", result)
        score_band = {
            "Unsuitable": (0, 44),
            "Partially Suitable": (45, 69),
            "Suitable": (70, 100),
        }[result["suitability"]]
        self.assertGreaterEqual(result["score"], score_band[0])
        self.assertLessEqual(result["score"], score_band[1])
        self.assertIn("Python", result["matched_skills"])
        self.assertEqual(result["missing_mandatory_skills"], [])
        self.assertEqual(result["experience_assessment"]["status"], "meets")
        self.assertEqual(result["qualification_assessment"]["status"], "meets")
        self.assertTrue(result["explanation"])

    def test_empty_input_is_returned_with_warnings(self) -> None:
        result = predict("", "")
        self.assertEqual(result["missing_mandatory_skills"], [])
        self.assertIn("Resume text is empty.", result["warnings"])
        self.assertIn("Job description is empty.", result["warnings"])
        self.assertNotIn("missing mandatory skill count was 4.00", result["explanation"])
        self.assertFalse(result["reliable"])

    def test_none_whitespace_bytes_and_other_values_are_safe(self) -> None:
        for result in (
            predict(None, None),
            predict("   ", "\t\n"),
            predict(b"Python SQL", JOB_DESCRIPTION.encode("utf-8")),
            predict(object(), JOB_DESCRIPTION),
        ):
            json.dumps(result, allow_nan=False)
            self.assertIn("reliable", result)

    def test_very_long_input_is_truncated_and_unreliable(self) -> None:
        result = predict("Python " * 15_000, JOB_DESCRIPTION)
        self.assertFalse(result["reliable"])
        self.assertTrue(any("truncated" in note for note in result["reliability_notes"]))
        self.assertTrue(any("truncated" in warning for warning in result["warnings"]))

    def test_emoji_non_english_and_html_inputs_are_safe(self) -> None:
        for text in (
            "👩‍💻🚀",
            "\u7ecf\u9a8c\u4e30\u5bcc\u7684\u6570\u636e\u5de5\u7a0b\u5e08",
            "<html><body><h1>Python developer</h1></body></html>",
        ):
            result = predict(text, JOB_DESCRIPTION)
            json.dumps(result, allow_nan=False)
        non_english = predict("\u7ecf\u9a8c\u4e30\u5bcc\u7684\u6570\u636e\u5de5\u7a0b\u5e08", JOB_DESCRIPTION)
        self.assertTrue(any("non-ASCII" in warning for warning in non_english["warnings"]))

    def test_identical_resume_and_job_description_is_safe(self) -> None:
        result = predict(RESUME, RESUME)
        self.assertIn(result["suitability"], {"Suitable", "Partially Suitable", "Unsuitable"})

    def test_resume_only_and_job_description_only_are_unreliable(self) -> None:
        resume_only = predict(RESUME, "")
        job_only = predict("", JOB_DESCRIPTION)
        self.assertFalse(resume_only["reliable"])
        self.assertFalse(job_only["reliable"])
        self.assertEqual(resume_only["experience_assessment"]["status"], "unknown")
        self.assertEqual(job_only["qualification_assessment"]["status"], "unknown")

    def test_predictions_are_deterministic_and_whitespace_normalized(self) -> None:
        first = predict(RESUME, JOB_DESCRIPTION)
        repeated = predict(RESUME, JOB_DESCRIPTION)
        whitespace_variant = predict(
            "  " + RESUME.replace("\n", "   \n  ") + "  ",
            "  " + JOB_DESCRIPTION.replace("\n", "  \n ") + "  ",
        )
        self.assertEqual(first, repeated)
        self.assertEqual(first, whitespace_variant)

    def test_feature_transformer_runs_once_per_prediction(self) -> None:
        matcher = _load_model()
        transformer_type = type(matcher.estimator.named_steps["features"])
        original_transform = transformer_type.transform
        with patch.object(
            transformer_type,
            "transform",
            autospec=True,
            wraps=original_transform,
        ) as transform:
            predict(RESUME, JOB_DESCRIPTION)
        self.assertEqual(transform.call_count, 1)

    def test_shap_failure_uses_feature_importances_and_adds_warning(self) -> None:
        with patch("src.predict._explanation", side_effect=RuntimeError("test failure")):
            result = predict(RESUME, JOB_DESCRIPTION)
        self.assertIn("global importance", result["explanation"])
        self.assertTrue(any("SHAP explanation failed" in item for item in result["warnings"]))

    def test_explanation_formats_skill_counts_as_integer_sentence(self) -> None:
        features = pd.DataFrame(
            [
                {
                    "matched_mandatory_skill_count": 1.0,
                    "missing_mandatory_skill_count": 1.0,
                }
            ]
        )
        classifier = SimpleNamespace(classes_=["Suitable"])
        shap_result = SimpleNamespace(values=[np.asarray([[0.7]])])
        with patch("src.predict._load_explainer", return_value=lambda _: shap_result):
            explanation = _explanation(
                np.asarray([[1.0]]),
                np.asarray(["matched_mandatory_skill_count"]),
                features,
                classifier,
                "Suitable",
            )

        self.assertIn(
            "Matched 1 of 2 recognised mandatory skills (supports this rating)",
            explanation,
        )
        self.assertNotIn("weighed against", explanation)

    def test_model_failure_returns_explicit_non_reliable_result(self) -> None:
        with patch("src.predict._load_model", side_effect=OSError("missing model")):
            result = predict(RESUME, JOB_DESCRIPTION)
        self.assertFalse(result["reliable"])
        self.assertTrue(any("placeholder, not a result" in item for item in result["warnings"]))

    def test_explicit_no_degree_requirement_is_met(self) -> None:
        result = predict(RESUME, "Required skills: Python. No degree required.")
        self.assertEqual(result["qualification_assessment"]["required"], "none")
        self.assertEqual(result["qualification_assessment"]["status"], "meets")

    def test_in_progress_degree_requires_jd_to_accept_current_students(self) -> None:
        resume = (
            "PROFILE\nData Analyst Intern\nSKILLS\nPython; SQL; Tableau\n"
            "EDUCATION\nB.Tech in Computer Science, 2027"
        )
        pursuing_jd = (
            "Data Analyst Intern\nRequirements:\n- Python and SQL\n"
            "- Currently pursuing a Bachelor's degree in Computer Science or related field"
        )
        accepted = predict(resume, pursuing_jd)["qualification_assessment"]
        self.assertEqual(accepted["required"], "bachelor")
        self.assertEqual(accepted["candidate"], "bachelor")
        self.assertTrue(accepted["in_progress"])
        self.assertEqual(accepted["status"], "meets")

        completed_degree_required = (
            "Data Analyst Intern\nRequirements:\n- Bachelor's degree in Computer Science"
        )
        unverified = predict(resume, completed_degree_required)["qualification_assessment"]
        self.assertEqual(unverified["status"], "unknown")
        self.assertTrue(unverified["in_progress"])
        self.assertIn("does not state", unverified["note"])

    def test_analyst_example_matches_one_skill_from_an_or_requirement(self) -> None:
        resume = (
            "PROFILE\nData Analyst Intern with academic projects in reporting and data analysis.\n"
            "SKILLS\nPython; SQL; Pandas; NumPy; scikit-learn; Tableau; Git\n"
            "EDUCATION\nB.Tech in Computer Science, 2027"
        )
        jd = (
            "Data Analyst Intern\nRequirements:\n- Python and SQL\n"
            "- Tableau or Power BI\n"
            "- Currently pursuing a Bachelor's degree in Computer Science or related field"
        )
        result = predict(resume, jd)
        self.assertIn("SQL", result["matched_skills"])
        self.assertIn("Tableau", result["matched_skills"])
        self.assertNotIn("Power BI", result["missing_mandatory_skills"])
        self.assertNotIn("Related Field", result["unverified_requirements"])
        self.assertIn("mandatory-skill coverage was 100%", result["explanation"])
        self.assertIn("Matched 3 of 3 recognised mandatory skills", result["explanation"])
        assessment = result["qualification_assessment"]
        self.assertEqual(assessment["candidate"], "bachelor")
        self.assertTrue(assessment["in_progress"])
        self.assertEqual(assessment["status"], "meets")

    def test_pdf_failure_is_reported_without_raising(self) -> None:
        with self.assertLogs("src.predict", level="WARNING"):
            text, failed = extract_resume_pdf(b"not a PDF")
        self.assertIsNone(text)
        self.assertTrue(failed)

    def test_unseen_skills_are_not_reported_as_confirmed_gaps(self) -> None:
        description = (
            "Required skills: quantum widget orchestration and neural quantum relay."
        )
        result = predict(RESUME, description)
        self.assertEqual(result["missing_mandatory_skills"], [])
        self.assertTrue(
            any("supported taxonomy" in item for item in result["unverified_requirements"])
        )
        self.assertTrue(any("skill matching may be incomplete" in item for item in result["warnings"]))

    def test_open_vocabulary_requirements_are_matched_or_unverified(self) -> None:
        description = "Required skills: Looker Studio and Apache Airflow."
        matched = predict(
            RESUME + "\nEXPERIENCE\nCreated dashboards with Looker Studio and Apache Airflow.",
            description,
        )
        self.assertIn("Looker Studio", matched["matched_skills"])
        self.assertIn("Apache Airflow", matched["matched_skills"])
        self.assertEqual(matched["missing_mandatory_skills"], [])
        self.assertEqual(matched["unverified_requirements"], [])

        absent = predict(RESUME, description)
        self.assertEqual(absent["missing_mandatory_skills"], [])
        self.assertTrue(
            any("Looker Studio (not in the skill vocabulary" in item
                for item in absent["unverified_requirements"])
        )
        self.assertTrue(
            any("Apache Airflow (not in the skill vocabulary" in item
                for item in absent["unverified_requirements"])
        )
        self.assertTrue(any("More than 30%" in item for item in absent["warnings"]))
        self.assertIn("2 unrecognised JD terms", absent["explanation"])

    def test_non_english_and_overlong_text_are_flagged(self) -> None:
        non_english = predict("\u7ecf\u9a8c\u4e30\u5bcc\u7684\u6570\u636e\u5de5\u7a0b\u5e08", JOB_DESCRIPTION)
        self.assertTrue(any("non-ASCII" in item for item in non_english["warnings"]))

        overlong = predict(("Resume text. " * 4_000), JOB_DESCRIPTION)
        self.assertTrue(any("truncated" in item for item in overlong["warnings"]))

    def test_prediction_is_json_serializable(self) -> None:
        result = predict(RESUME, JOB_DESCRIPTION)
        json.dumps(result, allow_nan=False)
