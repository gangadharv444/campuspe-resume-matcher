"""Build explainable resume–job pair features without fitting on held-out rows."""

from __future__ import annotations

import logging
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from src.preprocess import (
    JobRequirements,
    clean_text,
    extract_education_level,
    extract_role_family,
    extract_skills,
    extract_title,
    extract_years_of_experience,
    match_open_terms,
    parse_job_description,
    split_resume_sections,
)
from src.skills_taxonomy import FAMILY_RELATIONSHIPS, RELATED_SKILL_GROUPS, SKILL_TAXONOMY


LOGGER = logging.getLogger(__name__)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REQUIRED_TEXT_COLUMNS = ("resume_text", "jd_text")
_MISSING = float("nan")
_EDUCATION_RANK = {"none": 0, "diploma": 1, "bachelor": 2, "master": 3, "phd": 4}
_SKILL_CATEGORY_SIZE = {
    skill: len(skills)
    for family_categories in SKILL_TAXONOMY.values()
    for skills in family_categories.values()
    for skill in skills
}
_SKILL_GROUPS: dict[str, set[str]] = {}
for _group in RELATED_SKILL_GROUPS.values():
    for _skill in _group:
        _SKILL_GROUPS.setdefault(_skill, set()).update(_group)


class TextEncoder(Protocol):
    """Describe the subset of SentenceTransformer used by the feature builder."""

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Return one vector for each supplied text."""


@lru_cache(maxsize=2)
def _load_sentence_encoder(model_name: str) -> TextEncoder:
    """Reuse the downloaded model across builders and transforms."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Sentence embeddings require sentence-transformers; install requirements.txt."
        ) from error
    return SentenceTransformer(model_name)


def _as_text(value: object) -> str:
    """Convert nullable pair cells to text without confusing nulls with literal strings."""
    if value is None or pd.isna(value):
        return ""
    return clean_text(str(value))


def _coverage(required: set[str], resume: set[str], missing: bool) -> float:
    """Avoid converting absent skill evidence into a confirmed zero match."""
    if missing or not required:
        return _MISSING
    return len(required & resume) / len(required)


def _matched_count(required: set[str], resume: set[str], missing: bool) -> float:
    """Keep unknown counts null until both sides contain extractable skills."""
    if missing:
        return _MISSING
    return float(len(required & resume))


def _missing_count(required: set[str], resume: set[str], missing: bool) -> float:
    """Count only stated requirements that are absent from stated resume skills."""
    if missing:
        return _MISSING
    return float(len(required - resume))


def _weighted_skill_overlap(required: set[str], resume: set[str], missing: bool) -> float:
    """Give small taxonomy categories more weight than broad categories."""
    if missing or not required:
        return _MISSING
    weights = {skill: 1 / math.sqrt(_SKILL_CATEGORY_SIZE.get(skill, 1)) for skill in required}
    total_weight = sum(weights.values())
    return sum(weight for skill, weight in weights.items() if skill in resume) / total_weight


def _related_coverage(required: set[str], resume: set[str], missing: bool) -> float:
    """Credit exact matches fully and curated related skills partially."""
    if missing or not required:
        return _MISSING
    total = 0.0
    for skill in required:
        if skill in resume:
            total += 1.0
        elif _SKILL_GROUPS.get(skill, set()) & resume:
            total += 0.5
    return total / len(required)


def _title_similarity(resume_title: str | None, job_title: str | None) -> float:
    """Compare title tokens while ignoring generic seniority and role suffixes."""
    if not resume_title or not job_title:
        return _MISSING
    ignored = {"senior", "junior", "lead", "entry", "associate", "specialist", "professional"}
    resume_tokens = set(re.findall(r"[a-z0-9]+", resume_title.casefold())) - ignored
    job_tokens = set(re.findall(r"[a-z0-9]+", job_title.casefold())) - ignored
    union = resume_tokens | job_tokens
    return len(resume_tokens & job_tokens) / len(union) if union else _MISSING


def _family_similarity(
    resume_family: str | None,
    job_family: str | None,
) -> float:
    """Score same-family and adjacent-family experience with a symmetric map."""
    if not resume_family or not job_family:
        return _MISSING
    if resume_family == job_family:
        return 1.0
    if (
        job_family in FAMILY_RELATIONSHIPS.get(resume_family, ())
        or resume_family in FAMILY_RELATIONSHIPS.get(job_family, ())
    ):
        return 0.5
    return 0.0


def _requirement_text(requirements: JobRequirements) -> str:
    """Build the compact skill-and-qualification text used by the second embedding."""
    pieces = [
        *sorted(requirements.mandatory_skills, key=str.casefold),
        *sorted(requirements.preferred_skills, key=str.casefold),
        *sorted(requirements.open_terms_mandatory, key=str.casefold),
        *sorted(requirements.open_terms_preferred, key=str.casefold),
    ]
    if requirements.min_experience_years is not None:
        pieces.append(f"{requirements.min_experience_years:g} years experience")
    if requirements.required_degree:
        pieces.append(f"{requirements.required_degree} degree")
    return "; ".join(pieces)


def _skill_features(
    resume_text: str,
    resume_skills: set[str],
    resume_skills_missing: bool,
    requirements: JobRequirements,
) -> dict[str, float]:
    """Keep hard requirements, preferences, and missing evidence separately measurable."""
    mandatory = set(requirements.mandatory_skills)
    preferred = set(requirements.preferred_skills)
    alternative_groups = [
        set(group) & mandatory
        for group in requirements.mandatory_skill_alternatives
        if set(group) & mandatory
    ]
    alternative_members = set().union(*alternative_groups) if alternative_groups else set()
    mandatory_core = mandatory - alternative_members
    effective_mandatory = mandatory_core | {
        next(iter(sorted(group & resume_skills, key=str.casefold)))
        if group & resume_skills
        else next(iter(sorted(group, key=str.casefold)))
        for group in alternative_groups
    }
    matched_mandatory_units = len(mandatory_core & resume_skills) + sum(
        bool(group & resume_skills) for group in alternative_groups
    )
    mandatory_unit_count = len(mandatory_core) + len(alternative_groups)
    open_mandatory = set(requirements.open_terms_mandatory)
    open_preferred = set(requirements.open_terms_preferred)
    open_terms = open_mandatory | open_preferred
    open_matches = match_open_terms(resume_text, open_terms)
    all_requirements = effective_mandatory | preferred
    mandatory_unavailable = resume_skills_missing or requirements.mandatory_skills_not_stated
    preferred_unavailable = resume_skills_missing or requirements.preferred_skills_not_stated
    return {
        "mandatory_skill_coverage": (
            matched_mandatory_units / mandatory_unit_count
            if not mandatory_unavailable and mandatory_unit_count
            else _MISSING
        ),
        "preferred_skill_coverage": _coverage(preferred, resume_skills, preferred_unavailable),
        "matched_mandatory_skill_count": (
            float(matched_mandatory_units) if not mandatory_unavailable else _MISSING
        ),
        "missing_mandatory_skill_count": (
            float(mandatory_unit_count - matched_mandatory_units)
            if not mandatory_unavailable
            else _MISSING
        ),
        "matched_preferred_skill_count": _matched_count(preferred, resume_skills, preferred_unavailable),
        "missing_preferred_skill_count": _missing_count(preferred, resume_skills, preferred_unavailable),
        "resume_skills_missing": float(resume_skills_missing),
        "mandatory_skills_not_stated": float(requirements.mandatory_skills_not_stated),
        "preferred_skills_not_stated": float(requirements.preferred_skills_not_stated),
        "mandatory_skill_list_empty": float(not mandatory and not requirements.mandatory_skills_not_stated),
        "preferred_skill_list_empty": float(not preferred and not requirements.preferred_skills_not_stated),
        "skill_jaccard": (
            len(resume_skills & all_requirements) / len(resume_skills | all_requirements)
            if not resume_skills_missing and all_requirements
            else _MISSING
        ),
        "weighted_skill_overlap": _weighted_skill_overlap(
            all_requirements,
            resume_skills,
            resume_skills_missing or not all_requirements,
        ),
        "related_skill_coverage": _related_coverage(
            effective_mandatory,
            resume_skills,
            mandatory_unavailable,
        ),
        "open_mandatory_coverage": (
            len(open_matches & open_mandatory) / len(open_mandatory)
            if open_mandatory
            else _MISSING
        ),
        "open_preferred_coverage": (
            len(open_matches & open_preferred) / len(open_preferred)
            if open_preferred
            else _MISSING
        ),
        "open_term_count": float(len(open_terms)) if open_terms else _MISSING,
        "open_terms_missing": (
            float(len(open_terms - open_matches)) if open_terms else _MISSING
        ),
        "open_terms_not_stated": float(not bool(open_terms)),
        "open_mandatory_not_stated": float(not bool(open_mandatory)),
        "open_preferred_not_stated": float(not bool(open_preferred)),
    }


def _experience_education_features(
    resume_text: str,
    education_section: str | None,
    requirements: JobRequirements,
) -> dict[str, float]:
    """Keep missing experience and education distinct from confirmed shortfalls."""
    resume_years, experience_missing = extract_years_of_experience(resume_text)
    education, education_missing = extract_education_level(education_section or resume_text)
    experience_gap = _MISSING
    experience_ratio = _MISSING
    if resume_years is not None and requirements.min_experience_years is not None:
        experience_gap = resume_years - requirements.min_experience_years
        if requirements.min_experience_years > 0:
            experience_ratio = resume_years / requirements.min_experience_years

    education_match = _MISSING
    if not requirements.required_degree_not_stated:
        if requirements.required_degree is None or requirements.required_degree == "none":
            education_match = 1.0
        elif not education_missing and education is not None:
            education_match = float(
                _EDUCATION_RANK[education] >= _EDUCATION_RANK[requirements.required_degree]
            )
    return {
        "experience_gap": experience_gap,
        "experience_ratio": experience_ratio,
        "experience_missing": float(experience_missing),
        "experience_requirement_missing": float(requirements.min_experience_not_stated),
        "education_match": education_match,
        "education_missing": float(education_missing),
        "education_requirement_missing": float(requirements.required_degree_not_stated),
    }


def _role_title_features(
    resume_text: str,
    requirements: JobRequirements,
) -> dict[str, float]:
    """Compare role context only when the resume and posting provide evidence."""
    resume_family, resume_family_missing = extract_role_family(resume_text)
    job_family = requirements.role_family
    job_family_missing = not bool(job_family)
    resume_title, resume_title_missing = extract_title(resume_text)
    title_similarity = (
        _MISSING
        if resume_title_missing or requirements.title_not_stated
        else _title_similarity(resume_title, requirements.title)
    )
    return {
        "role_family_similarity": _family_similarity(resume_family, job_family),
        "role_family_missing": float(resume_family_missing or job_family_missing),
        "title_similarity": title_similarity,
    }


def _resume_shape_features(
    resume_text: str,
    jd_text: str,
    resume_skills: set[str],
    resume_skills_missing: bool,
    sections: dict[str, str | None],
    requirements: JobRequirements,
) -> tuple[dict[str, float], str, str]:
    """Measure resume layout and retain the exact text views needed for embeddings."""
    experience_section = sections["experience"]
    skills_section = sections["skills"]
    section_skills, section_skills_missing = extract_skills(skills_section)
    if skills_section is None and not resume_skills_missing:
        skills_section_text = "; ".join(sorted(resume_skills, key=str.casefold))
        section_skills = set(resume_skills)
        section_skills_missing = False
    else:
        skills_section_text = skills_section or ""
    experience_skills, _ = extract_skills(experience_section)
    project_skills, _ = extract_skills(sections["projects"])
    contextual_skills = experience_skills | project_skills
    word_count = len(resume_text.split())
    has_context_section = experience_section is not None or sections["projects"] is not None
    if not has_context_section or section_skills_missing or not section_skills:
        keyword_stuffing = _MISSING
    else:
        keyword_stuffing = 1 - len(section_skills & contextual_skills) / len(section_skills)
    requirements_text = _requirement_text(requirements) or jd_text
    skills_embedding_missing = not bool(skills_section_text)
    features = {
        "resume_length_chars": float(len(resume_text)),
        "resume_length_words": float(word_count),
        "skill_density": (
            len(resume_skills) / word_count
            if word_count and not resume_skills_missing
            else _MISSING
        ),
        "keyword_stuffing_indicator": keyword_stuffing,
        "skills_section_missing": float(skills_section is None),
        "experience_section_missing": float(experience_section is None),
        "skills_section_embedding_missing": float(skills_embedding_missing),
        "requirements_embedding_missing": float(not bool(requirements_text)),
    }
    return features, skills_section_text, requirements_text


def _pair_features(resume_text: str, jd_text: str) -> tuple[dict[str, float], str, str]:
    """Extract interpretable fields and retain text views for vector features."""
    sections = split_resume_sections(resume_text)
    resume_skills, resume_skills_missing = extract_skills(resume_text)
    requirements = parse_job_description(jd_text)
    features = {
        "resume_text_missing": float(not bool(resume_text)),
        "jd_text_missing": float(not bool(jd_text)),
        **_skill_features(resume_text, resume_skills, resume_skills_missing, requirements),
        **_experience_education_features(resume_text, sections["education"], requirements),
        **_role_title_features(resume_text, requirements),
    }
    shape_features, skills_section_text, requirements_text = _resume_shape_features(
        resume_text,
        jd_text,
        resume_skills,
        resume_skills_missing,
        sections,
        requirements,
    )
    features.update(shape_features)
    features.update({
        "tfidf_cosine": _MISSING,
        "embedding_text_cosine": _MISSING,
        "embedding_skills_cosine": _MISSING,
    })
    return features, skills_section_text, requirements_text


def load_pair_texts(pairs: pd.DataFrame, data_dir: str | Path) -> pd.DataFrame:
    """Join generated pair IDs to source documents while caching repeated reads."""
    required = {"resume_id", "jd_id"}
    missing_columns = required - set(pairs.columns)
    if missing_columns:
        raise ValueError(f"pairs is missing required columns: {sorted(missing_columns)}")
    root = Path(data_dir)
    resume_cache: dict[str, str] = {}
    jd_cache: dict[str, str] = {}
    resume_texts: list[str] = []
    jd_texts: list[str] = []
    for resume_id, jd_id in zip(pairs["resume_id"], pairs["jd_id"]):
        resume_key = str(resume_id)
        jd_key = str(jd_id)
        if resume_key not in resume_cache:
            resume_path = root / "resumes" / f"{resume_key}.txt"
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume text file not found: {resume_path}")
            resume_cache[resume_key] = resume_path.read_text(encoding="utf-8")
        if jd_key not in jd_cache:
            jd_path = root / "jds" / f"{jd_key}.txt"
            if not jd_path.is_file():
                raise FileNotFoundError(f"Job-description text file not found: {jd_path}")
            jd_cache[jd_key] = jd_path.read_text(encoding="utf-8")
        resume_texts.append(resume_cache[resume_key])
        jd_texts.append(jd_cache[jd_key])
    enriched = pairs.copy()
    enriched["resume_text"] = resume_texts
    enriched["jd_text"] = jd_texts
    return enriched


class PairFeatureBuilder:
    """Fit text transforms on one training fold and reuse them for every split."""

    def __init__(
        self,
        *,
        include_embeddings: bool = True,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        encoder: TextEncoder | None = None,
    ) -> None:
        """Keep model loading lazy so callers can inspect non-embedding features offline."""
        self.include_embeddings = include_embeddings
        self.embedding_model_name = embedding_model_name
        self._encoder = encoder
        self._vectorizer = None
        self._fitted = False
        self._embedding_cache: dict[str, np.ndarray] = {}

    def fit(self, training_pairs: pd.DataFrame) -> PairFeatureBuilder:
        """Learn TF-IDF vocabulary only from the rows explicitly passed as training."""
        self._validate_pairs(training_pairs)
        if "split" in training_pairs.columns:
            splits = set(training_pairs["split"].dropna().astype(str).str.casefold())
            if splits and splits != {"train"}:
                raise ValueError("TF-IDF must be fit using training-fold rows only.")
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [
            *_text_column(training_pairs, "resume_text"),
            *_text_column(training_pairs, "jd_text"),
        ]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
        try:
            vectorizer.fit(corpus)
        except ValueError as error:
            raise ValueError(
                "TF-IDF could not fit: training-fold text must contain at least one token."
            ) from error
        self._vectorizer = vectorizer
        self._fitted = True
        return self

    def transform(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """Create aligned numeric features using the previously fitted fold state."""
        self._validate_pairs(pairs)
        if not self._fitted or self._vectorizer is None:
            raise RuntimeError("Call fit(training_pairs) before transform(pairs).")
        if pairs.empty:
            columns = list(_pair_features("", "")[0])
            if not self.include_embeddings:
                columns = [
                    column for column in columns
                    if column not in {"embedding_text_cosine", "embedding_skills_cosine"}
                ]
            return pd.DataFrame(index=pairs.index, columns=columns, dtype=float)
        resume_texts = _text_column(pairs, "resume_text")
        jd_texts = _text_column(pairs, "jd_text")
        rows: list[dict[str, float]] = []
        skill_views: list[tuple[str, str]] = []
        for resume_text, jd_text in zip(resume_texts, jd_texts):
            features, skills_text, requirements_text = _pair_features(
                resume_text,
                jd_text,
            )
            rows.append(features)
            skill_views.append((skills_text, requirements_text))

        document_vectors = self._vectorizer.transform([*resume_texts, *jd_texts])
        count = len(pairs)
        resume_vectors = document_vectors[:count]
        jd_vectors = document_vectors[count:]
        tfidf_scores = np.asarray(
            resume_vectors.multiply(jd_vectors).sum(axis=1)
        ).ravel()
        for index, score in enumerate(tfidf_scores):
            if rows[index]["resume_text_missing"] or rows[index]["jd_text_missing"]:
                rows[index]["tfidf_cosine"] = _MISSING
            else:
                rows[index]["tfidf_cosine"] = float(score)

        if self.include_embeddings:
            self._add_embedding_features(rows, resume_texts, jd_texts, skill_views)
        else:
            for row in rows:
                row.pop("embedding_text_cosine")
                row.pop("embedding_skills_cosine")
        return pd.DataFrame(rows, index=pairs.index)

    def fit_transform(self, training_pairs: pd.DataFrame) -> pd.DataFrame:
        """Fit on the supplied fold and return that fold's features in one call."""
        return self.fit(training_pairs).transform(training_pairs)

    def _add_embedding_features(
        self,
        rows: list[dict[str, float]],
        resume_texts: list[str],
        jd_texts: list[str],
        skill_views: list[tuple[str, str]],
    ) -> None:
        """Encode unique text once and cache vectors for repeated resume and JD IDs."""
        texts = {
            text
            for text in [*resume_texts, *jd_texts, *(view[0] for view in skill_views), *(view[1] for view in skill_views)]
            if text
        }
        missing = sorted(text for text in texts if text not in self._embedding_cache)
        if missing:
            encoder = self._encoder or _load_sentence_encoder(self.embedding_model_name)
            encoded = np.asarray(
                encoder.encode(
                    missing,
                    batch_size=32,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            if encoded.ndim != 2 or encoded.shape[0] != len(missing):
                raise ValueError("Sentence encoder must return one vector per text.")
            for text, vector in zip(missing, encoded):
                self._embedding_cache[text] = vector

        for index, (resume_text, jd_text) in enumerate(zip(resume_texts, jd_texts)):
            if resume_text and jd_text:
                rows[index]["embedding_text_cosine"] = _cosine(
                    self._embedding_cache[resume_text],
                    self._embedding_cache[jd_text],
                )
            skills_text, requirements_text = skill_views[index]
            if skills_text and requirements_text:
                rows[index]["embedding_skills_cosine"] = _cosine(
                    self._embedding_cache[skills_text],
                    self._embedding_cache[requirements_text],
                )

    @staticmethod
    def _validate_pairs(pairs: pd.DataFrame) -> None:
        """Fail early when callers omit the text needed to construct pair features."""
        missing = set(REQUIRED_TEXT_COLUMNS) - set(pairs.columns)
        if missing:
            raise ValueError(f"pairs is missing required columns: {sorted(missing)}")


def _text_column(pairs: pd.DataFrame, column: str) -> list[str]:
    """Normalize nullable document cells while retaining missingness in features."""
    return [_as_text(value) for value in pairs[column].tolist()]


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    """Return a stable cosine score and preserve undefined zero-vector comparisons."""
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return _MISSING
    return float(np.dot(left, right) / denominator)
