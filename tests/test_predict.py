from __future__ import annotations

import json
import unittest

from src.predict import extract_resume_pdf, predict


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

    def test_explicit_no_degree_requirement_is_met(self) -> None:
        result = predict(RESUME, "Required skills: Python. No degree required.")
        self.assertEqual(result["qualification_assessment"]["required"], "none")
        self.assertEqual(result["qualification_assessment"]["status"], "meets")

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

    def test_non_english_and_overlong_text_are_flagged(self) -> None:
        non_english = predict("\u7ecf\u9a8c\u4e30\u5bcc\u7684\u6570\u636e\u5de5\u7a0b\u5e08", JOB_DESCRIPTION)
        self.assertTrue(any("non-ASCII" in item for item in non_english["warnings"]))

        overlong = predict(("Resume text. " * 4_000), JOB_DESCRIPTION)
        self.assertTrue(any("truncated" in item for item in overlong["warnings"]))

    def test_prediction_is_json_serializable(self) -> None:
        result = predict(RESUME, JOB_DESCRIPTION)
        json.dumps(result, allow_nan=False)
