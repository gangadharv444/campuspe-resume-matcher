from __future__ import annotations

import re
import unittest

from src.perturbations import ALL_PERTURBATIONS, perturb_record


class PerturbationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            "pair_id": "pair_001",
            "jd_id": "jd_001",
            "job_family": "data and machine learning",
            "label": "Suitable",
            "score": 82,
            "resume_text": (
                "Data and Machine Learning professional\n"
                "PROFILE\nData analyst with reporting experience.\n"
                "SKILLS\n- Python\n- JavaScript\n- machine learning\n"
                "EXPERIENCE\nBuilt dashboards and models.\n"
                "EDUCATION\nBachelor's degree"
            ),
            "jd_text": (
                "Data Analyst (data and machine learning)\n"
                "Role family: data and machine learning\n"
                "Team: data and machine learning; level: Entry\n"
                "Requirements:\n- Python\n- JavaScript\n"
                "Preferred skills: machine learning"
            ),
        }

    def test_all_perturbations_are_deterministic_and_preserve_labels(self) -> None:
        first = perturb_record(self.record, seed=19)
        repeated = perturb_record(self.record, seed=19)

        self.assertEqual(first, repeated)
        self.assertEqual(first["label"], self.record["label"])
        self.assertEqual(first["score"], self.record["score"])
        self.assertEqual(first["pair_id"], "pair_001")
        self.assertTrue(first["is_augmented"])
        self.assertNotIn("Role family:", first["jd_text"])
        self.assertNotIn("Data and Machine Learning professional", first["resume_text"])
        self.assertNotIn("SKILLS", first["resume_text"].upper())
        self.assertIn("level: Entry", first["jd_text"])
        self.assertGreaterEqual(
            len(re.findall(r"(?:hiking|reading|cycling|history|music)", first["resume_text"], re.I)),
            1,
        )

    def test_each_requested_perturbation_changes_only_its_intended_text(self) -> None:
        family_removed = perturb_record(
            self.record, seed=4, operations=("remove_family",)
        )
        self.assertNotIn("Role family:", family_removed["jd_text"])
        self.assertNotIn("Data and Machine Learning professional", family_removed["resume_text"])

        aliased = perturb_record(self.record, seed=4, operations=("aliases",))
        self.assertNotEqual(aliased["resume_text"], self.record["resume_text"])
        self.assertEqual(aliased["label"], self.record["label"])

        layout = perturb_record(self.record, seed=4, operations=("layout",))
        self.assertNotRegex(layout["resume_text"], r"(?m)^\s*[-*•▪]\s")
        self.assertIn(
            layout["resume_text"].splitlines()[1],
            {"profile", "PROFILE"},
        )

        with_distractors = perturb_record(
            self.record, seed=4, operations=("distractors",)
        )
        resume_distractors = with_distractors["resume_text"].rsplit("\n\n", 1)[1]
        self.assertEqual(len(re.findall(r"[^.!?]+[.!?]", resume_distractors)), 3)

        without_skills = perturb_record(
            self.record, seed=4, operations=("remove_skills",)
        )
        self.assertNotIn("SKILLS", without_skills["resume_text"].upper())
        self.assertIn("EXPERIENCE", without_skills["resume_text"].upper())

        reordered = perturb_record(
            self.record, seed=4, operations=("shuffle_sections",)
        )
        self.assertNotEqual(reordered["resume_text"], self.record["resume_text"])
        self.assertEqual(reordered["label"], self.record["label"])

    def test_training_perturbations_are_a_supported_subset(self) -> None:
        from src.perturbations import TRAINING_PERTURBATIONS

        self.assertTrue(set(TRAINING_PERTURBATIONS).issubset(ALL_PERTURBATIONS))
        self.assertNotIn("remove_skills", TRAINING_PERTURBATIONS)
        self.assertNotIn("shuffle_sections", TRAINING_PERTURBATIONS)

    def test_unknown_operation_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown text perturbations"):
            perturb_record(self.record, seed=1, operations=("invented",))


if __name__ == "__main__":
    unittest.main()
