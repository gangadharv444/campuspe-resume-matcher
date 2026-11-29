from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.evaluate import (
    _alias_was_missed,
    _clip_scores,
    _score_band_disagreements,
    _score_band_label,
)
from src.train import _clip_score


class EvaluationTests(unittest.TestCase):
    def test_alias_diagnostic_ignores_dotted_suffixes(self) -> None:
        self.assertFalse(_alias_was_missed("Experience with Express.js"))
        self.assertFalse(_alias_was_missed("Experience with HubSpot CRM"))

        with patch("src.evaluate.extract_skills", return_value=(set(), False)):
            self.assertTrue(_alias_was_missed("Experience with JS"))

    def test_score_clipping_enforces_predicted_class_bands(self) -> None:
        raw_scores = np.asarray([44.0, 80.0, 60.0])
        predicted = ("Partially Suitable", "Unsuitable", "Suitable")
        clipped = _clip_scores(raw_scores, predicted)

        self.assertEqual(clipped.tolist(), [45, 44, 70])
        self.assertEqual(_score_band_disagreements(raw_scores, predicted).tolist(), [True] * 3)
        self.assertEqual(_score_band_disagreements(clipped, predicted).tolist(), [False] * 3)
        self.assertEqual(
            [_score_band_label(value) for value in (0, 44, 45, 69, 70, 100)],
            [
                "Unsuitable",
                "Unsuitable",
                "Partially Suitable",
                "Partially Suitable",
                "Suitable",
                "Suitable",
            ],
        )
        self.assertEqual(_clip_score(12.0, "Suitable"), 70)
