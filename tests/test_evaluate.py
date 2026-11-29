from __future__ import annotations

import unittest
from unittest.mock import patch

from src.evaluate import _alias_was_missed


class EvaluationTests(unittest.TestCase):
    def test_alias_diagnostic_ignores_dotted_suffixes(self) -> None:
        self.assertFalse(_alias_was_missed("Experience with Express.js"))
        self.assertFalse(_alias_was_missed("Experience with HubSpot CRM"))

        with patch("src.evaluate.extract_skills", return_value=(set(), False)):
            self.assertTrue(_alias_was_missed("Experience with JS"))
