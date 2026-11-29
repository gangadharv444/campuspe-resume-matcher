from __future__ import annotations

import logging
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.features import PairFeatureBuilder
from src.preprocess import (
    clean_text,
    extract_education_details,
    extract_education_level,
    extract_pdf_text,
    extract_role_family,
    extract_skills,
    extract_years_of_experience,
    match_open_terms,
    parse_job_description,
    split_resume_sections,
)


class PreprocessingTests(unittest.TestCase):
    def test_text_cleaning_sections_aliases_and_fuzzy_skills(self) -> None:
        cleaned = clean_text("  SUMMARY  \r\n\r\nSKILLS: Javascrpt; ML; AWS  ")
        self.assertEqual(cleaned, "SUMMARY\n\nSKILLS: Javascrpt; ML; AWS")
        sections = split_resume_sections(
            "SUMMARY\nDeveloper\n\nSKILLS\nJavascrpt; ML; AWS\n\nEDUCATION\nBSc"
        )
        self.assertIsNone(sections["experience"])
        self.assertEqual(sections["skills"], "Javascrpt; ML; AWS")
        skills, not_stated = extract_skills(sections["skills"])
        self.assertFalse(not_stated)
        self.assertEqual(skills, {"JavaScript", "machine learning", "Amazon Web Services"})
        self.assertEqual(
            extract_skills("Ruby on Rails and Express.js")[0],
            {"Ruby on Rails", "Express.js"},
        )
        self.assertEqual(
            extract_skills("market research; supply chain management")[0],
            {"market research", "supply chain management"},
        )

    def test_extractor_only_vocabulary_and_aliases(self) -> None:
        cases = (
            ("SQL", {"SQL"}),
            ("Power BI", {"Power BI"}),
            ("Node.js", {"Node.js"}),
            ("C++", {"C++"}),
            ("scikit-learn", {"scikit-learn"}),
            ("postgres", {"PostgreSQL"}),
            ("PowerBI", {"Power BI"}),
            ("NodeJS", {"Node.js"}),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_skills(text)[0], expected)

    def test_years_and_education_keep_missing_distinct_from_none(self) -> None:
        self.assertEqual(extract_years_of_experience("5 years of experience"), (5.0, False))
        self.assertEqual(
            extract_years_of_experience(
                "EXPERIENCE\nJan 2019 - Dec 2022\nEngineer"
            ),
            (4.0, False),
        )
        self.assertEqual(extract_years_of_experience("No work history"), (None, True))
        self.assertEqual(extract_education_level("Master's degree"), ("master", False))
        self.assertEqual(extract_education_level("No formal education"), ("none", False))
        self.assertEqual(extract_education_level(""), (None, True))

    def test_degree_abbreviations_map_to_their_education_levels(self) -> None:
        degree_cases = (
            ("B.Tech in Computer Science", "bachelor"),
            ("B.E. in Engineering", "bachelor"),
            ("BE in Engineering", "bachelor"),
            ("B.Sc in Statistics", "bachelor"),
            ("BCA", "bachelor"),
            ("B.Com", "bachelor"),
            ("BBA", "bachelor"),
            ("M.Tech in Engineering", "master"),
            ("M.E. in Engineering", "master"),
            ("MCA", "master"),
            ("M.Sc in Statistics", "master"),
            ("MBA", "master"),
            ("M.Com", "master"),
            ("PhD in Computer Science", "phd"),
            ("Diploma in Design", "diploma"),
            ("Polytechnic diploma", "diploma"),
        )
        for statement, expected in degree_cases:
            with self.subTest(statement=statement):
                self.assertEqual(extract_education_level(statement), (expected, False))

    def test_degree_progress_and_jd_pursuit_requirement(self) -> None:
        self.assertEqual(
            extract_education_details("B.Tech in Computer Science, 2027"),
            ("bachelor", False, True),
        )
        self.assertEqual(
            extract_education_details(
                "EDUCATION\nCurrently pursuing a Bachelor's degree in Computer Science"
            ),
            ("bachelor", False, True),
        )
        self.assertEqual(
            parse_job_description(
                "Currently pursuing a Bachelor's degree in Computer Science or related field"
            ).required_degree,
            "bachelor",
        )

    def test_required_degree_accepts_bullets_and_qualification_headings(self) -> None:
        self.assertEqual(
            parse_job_description("- Bachelor's degree in Computer Science").required_degree,
            "bachelor",
        )
        self.assertEqual(
            parse_job_description(
                "Qualifications:\n- B.Tech in Computer Science"
            ).required_degree,
            "bachelor",
        )

    def test_role_family_uses_transition_destination(self) -> None:
        self.assertEqual(
            extract_role_family(
                "Transitioning from design into marketing; transferable experience includes campaigns."
            ),
            ("marketing", False),
        )
        self.assertEqual(
            extract_role_family("Software Development professional"),
            ("software development", False),
        )

    def test_role_family_uses_titles_before_skill_votes(self) -> None:
        self.assertEqual(extract_role_family("Data Analyst Intern"), ("data and machine learning", False))
        self.assertEqual(
            extract_role_family("data analysis and machine learning projects"),
            ("data and machine learning", False),
        )
        self.assertEqual(
            parse_job_description(
                "Data Analyst Intern\nRequirements:\n- SQL\n- Tableau"
            ).role_family,
            "data and machine learning",
        )
        self.assertEqual(
            extract_role_family("PROFILE\nMarketing Analyst\nSKILLS\nSQL; Tableau"),
            ("marketing", False),
        )

    def test_role_family_can_be_inferred_from_requirement_and_resume_skills(self) -> None:
        self.assertEqual(
            parse_job_description("Requirements:\n- SQL\n- Tableau").role_family,
            "data and machine learning",
        )
        self.assertEqual(
            extract_role_family("SKILLS\nSQL; Tableau; Power BI"),
            ("data and machine learning", False),
        )

    def test_jd_parser_extracts_requirement_types_and_missing_flags(self) -> None:
        parsed = parse_job_description(
            "Senior Data and Machine Learning Specialist\n"
            "Role family: data and machine learning\n"
            "Required skills: Python, ML.\n"
            "Preferred skills: pandas.\n"
            "Minimum experience: 5 years.\n"
            "Education: master's degree required."
        )
        self.assertEqual(parsed.mandatory_skills, {"Python", "machine learning"})
        self.assertEqual(parsed.preferred_skills, {"pandas"})
        self.assertEqual(parsed.min_experience_years, 5.0)
        self.assertEqual(parsed.required_degree, "master")
        self.assertFalse(parsed.mandatory_skills_not_stated)
        self.assertFalse(parsed.preferred_skills_not_stated)
        self.assertFalse(parsed.min_experience_not_stated)
        self.assertFalse(parsed.required_degree_not_stated)
        self.assertEqual(
            parse_job_description("Minimum experience: 5-7 years.").min_experience_years,
            5.0,
        )
        semicolon_list = parse_job_description(
            "Required skills: Flask; .NET; C++ and FastAPI."
        )
        self.assertEqual(
            semicolon_list.mandatory_skills,
            {"Flask", ".NET", "C++", "FastAPI"},
        )

        missing = parse_job_description("A role with no stated criteria.")
        self.assertTrue(missing.mandatory_skills_not_stated)
        self.assertTrue(missing.preferred_skills_not_stated)
        self.assertTrue(missing.min_experience_not_stated)
        self.assertTrue(missing.required_degree_not_stated)
        self.assertTrue(parse_job_description("Required skills: Python.").title_not_stated)

    def test_open_vocabulary_terms_parse_by_requirement_type(self) -> None:
        parsed = parse_job_description(
            "Requirements:\n"
            "- Proficiency in Looker Studio and SQL\n"
            "- Knowledge of Apache Airflow\n"
            "Preferred skills:\n"
            "- Familiarity with Miro"
        )
        self.assertEqual(parsed.open_terms_mandatory, {"Looker Studio", "Apache Airflow"})
        self.assertEqual(parsed.open_terms_preferred, {"Miro"})
        self.assertEqual(parsed.mandatory_skills, {"SQL"})
        self.assertEqual(
            parse_job_description(
                "Looker Studio is required; Apache Airflow must be used."
            ).open_terms_mandatory,
            {"Looker Studio", "Apache Airflow"},
        )
        self.assertEqual(
            parse_job_description(
                "We require proficiency in Looker Studio."
            ).open_terms_mandatory,
            {"Looker Studio"},
        )

    def test_open_terms_match_normalized_text_and_high_confidence_typos(self) -> None:
        terms = {"Looker Studio", "Apache Airflow"}
        self.assertEqual(
            match_open_terms(
                "Built dashboards in LOOKER-STUDIO and workflows in Apache Airflow.",
                terms,
            ),
            terms,
        )
        self.assertEqual(
            match_open_terms("Built dashboards in Looker Studo.", {"Looker Studio"}),
            {"Looker Studio"},
        )

    def test_pdf_failure_is_reported_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_pdf = Path(temporary_directory) / "missing.pdf"
            with self.assertLogs("src.preprocess", level=logging.WARNING):
                result = extract_pdf_text(missing_pdf)
            invalid_pdf = Path(temporary_directory) / "invalid.pdf"
            invalid_pdf.write_text("not a PDF", encoding="utf-8")
            with self.assertLogs("src.preprocess", level=logging.WARNING):
                invalid_result = extract_pdf_text(invalid_pdf)
        self.assertEqual(result, (None, True))
        self.assertEqual(invalid_result, (None, True))


class _FakeEncoder:
    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        _ = batch_size, convert_to_numpy, show_progress_bar
        self.encoded.extend(sentences)
        return [
            [float(len(sentence)), float(sentence.casefold().count("python") + 1)]
            for sentence in sentences
        ]


class PairFeatureTests(unittest.TestCase):
    def test_open_vocabulary_pair_features_and_unstated_values(self) -> None:
        train = pd.DataFrame(
            [
                {
                    "resume_text": "Built dashboards in Looker Studio and workflows in Apache Airflow.",
                    "jd_text": (
                        "Requirements:\n- Looker Studio\n- Apache Airflow"
                    ),
                }
            ]
        )
        builder = PairFeatureBuilder(include_embeddings=False).fit(train)
        matched = builder.transform(train)
        self.assertEqual(matched.loc[0, "open_mandatory_coverage"], 1.0)
        self.assertEqual(matched.loc[0, "open_term_count"], 2.0)
        self.assertEqual(matched.loc[0, "open_terms_missing"], 0.0)
        self.assertEqual(matched.loc[0, "open_terms_not_stated"], 0.0)

        known_terms_only = builder.transform(
            pd.DataFrame(
                [
                    {
                        "resume_text": "SQL experience",
                        "jd_text": "Required skills: SQL.",
                    }
                ]
            )
        )
        self.assertTrue(math.isnan(known_terms_only.loc[0, "open_mandatory_coverage"]))
        self.assertTrue(math.isnan(known_terms_only.loc[0, "open_term_count"]))
        self.assertTrue(math.isnan(known_terms_only.loc[0, "open_terms_missing"]))
        self.assertEqual(known_terms_only.loc[0, "open_terms_not_stated"], 1.0)

    def test_or_skill_requirement_counts_as_one_mandatory_choice(self) -> None:
        pairs = pd.DataFrame(
            [
                {
                    "resume_text": "SKILLS\nPython; SQL; Tableau",
                    "jd_text": (
                        "Requirements:\n- Python and SQL\n- Tableau or Power BI"
                    ),
                }
            ]
        )
        features = PairFeatureBuilder(include_embeddings=False).fit(pairs).transform(pairs)

        self.assertEqual(features.loc[0, "mandatory_skill_coverage"], 1.0)
        self.assertEqual(features.loc[0, "matched_mandatory_skill_count"], 3.0)
        self.assertEqual(features.loc[0, "missing_mandatory_skill_count"], 0.0)

    def test_pair_table_job_family_hint_does_not_change_features(self) -> None:
        pairs = pd.DataFrame(
            [
                {
                    "split": "train",
                    "job_family": "software development",
                    "resume_text": "Data Analyst Intern\nSKILLS\nSQL; Tableau",
                    "jd_text": "Data Analyst Intern\nRequired skills: SQL and Tableau.",
                },
                {
                    "split": "train",
                    "job_family": "marketing",
                    "resume_text": "Data Analyst Intern\nSKILLS\nSQL; Tableau",
                    "jd_text": "Data Analyst Intern\nRequired skills: SQL and Tableau.",
                },
            ]
        )
        features = PairFeatureBuilder(include_embeddings=False).fit(pairs).transform(pairs)

        pd.testing.assert_frame_equal(features.iloc[[0]].reset_index(drop=True), features.iloc[[1]].reset_index(drop=True))
        self.assertEqual(features.loc[0, "role_family_similarity"], 1.0)

    def test_keyword_stuffing_counts_project_context(self) -> None:
        pairs = pd.DataFrame(
            [
                {
                    "split": "train",
                    "job_family": "software development",
                    "resume_text": (
                        "PROFILE\nDeveloper\nTECHNICAL TOOLKIT\nPython; Django; Flask\n"
                        "WORK EXPERIENCE\n3 years as a developer\n"
                        "SELECTED WORK\nBuilt APIs in Python and Django"
                    ),
                    "jd_text": (
                        "Software Development Engineer\n"
                        "Role family: software development\n"
                        "Required skills: Python, Django."
                    ),
                }
            ]
        )
        features = PairFeatureBuilder(include_embeddings=False).fit(pairs).transform(pairs)

        self.assertAlmostEqual(features.loc[0, "keyword_stuffing_indicator"], 1 / 3)

    def test_pair_features_missingness_embeddings_and_train_only_tfidf(self) -> None:
        train = pd.DataFrame(
            [
                {
                    "split": "train",
                    "job_family": "software development",
                    "resume_text": (
                        "PROFILE\nSoftware Development Engineer\nSKILLS\nPython; Django\n"
                        "EXPERIENCE\n5 years of experience with Python and Django.\n"
                        "EDUCATION\nBachelor's degree"
                    ),
                    "jd_text": (
                        "Senior Software Development Engineer\n"
                        "Role family: software development\n"
                        "Required skills: Python, Django.\n"
                        "Minimum experience: 3 years.\n"
                        "Education: bachelor's degree required."
                    ),
                }
            ]
        )
        test = pd.DataFrame(
            [
                {
                    "split": "test",
                    "job_family": "software development",
                    "resume_text": "PROFILE\nCandidate with quasarlexicon experience.\nSKILLS\nDjango",
                    "jd_text": "Required skills: Python.",
                },
                {
                    "split": "test",
                    "job_family": "software development",
                    "resume_text": "",
                    "jd_text": "Required skills: Python.",
                },
            ]
        )
        encoder = _FakeEncoder()
        builder = PairFeatureBuilder(encoder=encoder).fit(train)
        self.assertNotIn("quasarlexicon", builder._vectorizer.vocabulary_)
        features = builder.transform(test)

        self.assertEqual(features.loc[0, "mandatory_skill_coverage"], 0.0)
        self.assertTrue(math.isnan(features.loc[0, "experience_gap"]))
        self.assertEqual(features.loc[0, "experience_missing"], 1.0)
        self.assertTrue(math.isnan(features.loc[1, "mandatory_skill_coverage"]))
        self.assertEqual(features.loc[1, "resume_skills_missing"], 1.0)
        self.assertEqual(features.loc[1, "resume_text_missing"], 1.0)
        self.assertTrue(math.isfinite(features.loc[0, "tfidf_cosine"]))
        self.assertTrue(math.isfinite(features.loc[0, "embedding_text_cosine"]))
        self.assertTrue(math.isfinite(features.loc[0, "embedding_skills_cosine"]))
        self.assertIn("quasarlexicon", test.loc[0, "resume_text"])
        self.assertNotIn("quasarlexicon", builder._vectorizer.vocabulary_)
        no_degree_requirement = builder.transform(
            pd.DataFrame([{"resume_text": "", "jd_text": "No degree required."}])
        )
        self.assertEqual(no_degree_requirement.loc[0, "education_match"], 1.0)
        empty_features = builder.transform(
            pd.DataFrame(columns=["resume_text", "jd_text"])
        )
        self.assertEqual(empty_features.shape, (0, features.shape[1]))
        non_embedding_features = PairFeatureBuilder(include_embeddings=False).fit(train).transform(test)
        self.assertNotIn("embedding_text_cosine", non_embedding_features.columns)
        self.assertNotIn("embedding_skills_cosine", non_embedding_features.columns)

    def test_vectorizer_refuses_non_training_split(self) -> None:
        test_rows = pd.DataFrame(
            [{"split": "test", "resume_text": "resume words", "jd_text": "job words"}]
        )
        with self.assertRaisesRegex(ValueError, "training-fold"):
            PairFeatureBuilder(include_embeddings=False).fit(test_rows)


if __name__ == "__main__":
    unittest.main()
