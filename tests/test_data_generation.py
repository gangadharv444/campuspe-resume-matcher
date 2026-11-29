from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.generate_data import generate_dataset
from src.skills_taxonomy import (
    ALIASES,
    RELATED_SKILL_GROUPS,
    SKILL_TAXONOMY,
    all_skills,
    normalize_skill,
)


class SkillsTaxonomyTests(unittest.TestCase):
    def test_taxonomy_has_broad_family_coverage_and_aliases(self) -> None:
        self.assertGreaterEqual(len(SKILL_TAXONOMY), 8)
        self.assertGreaterEqual(len(all_skills()), 250)
        self.assertEqual(normalize_skill("JS"), "JavaScript")
        self.assertEqual(normalize_skill("ML"), "machine learning")
        self.assertEqual(normalize_skill("K8S"), "Kubernetes")
        canonical = set(all_skills())
        self.assertTrue(set(ALIASES.values()).issubset(canonical))
        self.assertTrue(
            all(
                skill in canonical
                for group in RELATED_SKILL_GROUPS.values()
                for skill in group
            )
        )


class DatasetGenerationTests(unittest.TestCase):
    def test_small_generation_has_unique_pairs_and_grouped_unseen_families(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            summary = generate_dataset(
                output_dir,
                n_jobs=10,
                n_resumes=100,
                pairs_per_job=10,
                seed=7,
            )
            with (output_dir / "pairs.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(summary["pair_count"], 100)
            self.assertEqual(len({row["pair_id"] for row in rows}), 100)
            self.assertEqual(len({(row["jd_id"], row["resume_id"]) for row in rows}), 100)
            self.assertEqual(len(list((output_dir / "resumes").glob("*.txt"))), 100)
            self.assertEqual(len(list((output_dir / "jds").glob("*.txt"))), 10)
            self.assertTrue(
                all(
                    row["split"] == "test_unseen_family"
                    for row in rows
                    if row["job_family"] in {"design", "operations"}
                )
            )
            job_splits: dict[str, set[str]] = {}
            for row in rows:
                job_splits.setdefault(row["jd_id"], set()).add(row["split"])
            self.assertTrue(all(len(splits) == 1 for splits in job_splits.values()))

    def test_test_jds_balance_seniority_and_keep_entry_in_training(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            summary = generate_dataset(
                output_dir,
                n_jobs=50,
                n_resumes=100,
                pairs_per_job=10,
                seed=23,
            )

        distribution = summary["seniority_distribution_by_split"]
        test_counts = distribution["test"]
        self.assertIn("Entry", test_counts)
        self.assertIn("Entry", distribution["train"])
        self.assertLessEqual(max(test_counts.values()) - min(test_counts.values()), 1)

    def test_fixed_seed_is_stable_across_python_hash_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            first = Path(temporary_directory) / "first"
            second = Path(temporary_directory) / "second"
            script = (
                "from pathlib import Path; import sys; "
                "from src.generate_data import generate_dataset; "
                "generate_dataset(Path(sys.argv[1]), n_jobs=10, "
                "n_resumes=100, pairs_per_job=10, seed=19)"
            )
            for output, hash_seed in ((first, "1"), (second, "27")):
                environment = os.environ.copy()
                environment["PYTHONHASHSEED"] = hash_seed
                subprocess.run(
                    [sys.executable, "-c", script, str(output)],
                    check=True,
                    env=environment,
                    capture_output=True,
                    text=True,
                )

            self.assertEqual(
                (first / "pairs.csv").read_bytes(),
                (second / "pairs.csv").read_bytes(),
            )
            first_resumes = sorted((path.name, path.read_bytes()) for path in (first / "resumes").glob("*.txt"))
            second_resumes = sorted((path.name, path.read_bytes()) for path in (second / "resumes").glob("*.txt"))
            self.assertEqual(first_resumes, second_resumes)


if __name__ == "__main__":
    unittest.main()
