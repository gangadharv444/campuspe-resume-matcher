"""Predict resume–job suitability and expose evidence without hiding unknowns."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from io import BytesIO
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocess import (
    clean_text,
    extract_education_details,
    extract_skills,
    extract_years_of_experience,
    match_open_terms,
    parse_job_description,
    split_resume_sections,
)
from src.train import LABELS, PROJECT_ROOT, SavedMatcher, _clip_score


LOGGER = logging.getLogger(__name__)
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
MAX_INPUT_CHARS = 50_000
SHORT_RESUME_CHARS = 80
SHORT_JOB_DESCRIPTION_CHARS = 40
EDUCATION_RANK = {"none": 0, "diploma": 1, "bachelor": 2, "master": 3, "phd": 4}

FEATURE_LABELS = {
    "mandatory_skill_coverage": "mandatory-skill coverage",
    "preferred_skill_coverage": "preferred-skill coverage",
    "matched_mandatory_skill_count": "matched mandatory skills",
    "missing_mandatory_skill_count": "missing mandatory skills",
    "matched_preferred_skill_count": "matched preferred skills",
    "missing_preferred_skill_count": "missing preferred skills",
    "related_skill_coverage": "related-skill coverage",
    "open_term_count": "unrecognised JD terms",
    "open_terms_missing": "unrecognised JD terms not found in the resume",
    "role_family_similarity": "role-family similarity",
    "title_similarity": "job-title similarity",
    "experience_gap": "experience relative to the minimum",
    "experience_ratio": "experience-to-requirement ratio",
    "education_match": "education match",
    "tfidf_cosine": "resume/JD text similarity",
    "keyword_stuffing_indicator": "skills lacking project/experience context",
    "skill_density": "resume skill density",
    "resume_skills_missing": "recognized resume skill evidence",
    "education_missing": "education information",
    "experience_missing": "experience information",
    "resume_length_chars": "resume character count",
    "resume_length_words": "resume word count",
}


@lru_cache(maxsize=1)
def _load_model() -> SavedMatcher:
    """Load the expensive trained artifact only when inference is first requested."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run `python -m src.train` first."
        )
    model = joblib.load(MODEL_PATH)
    if not isinstance(model, SavedMatcher):
        raise TypeError(f"Model artifact at {MODEL_PATH} is not a SavedMatcher.")
    return model


@lru_cache(maxsize=1)
def _load_explainer() -> Any:
    """Reuse one tree explainer for local explanations across predictions."""
    try:
        import shap
    except ImportError as error:
        raise RuntimeError(
            "SHAP explanations require the declared shap dependency; install requirements.txt."
        ) from error
    classifier = _load_model().estimator.named_steps["classifier"]
    return shap.TreeExplainer(classifier)


def _input_text(value: object, label: str, warnings: list[str]) -> tuple[str, bool]:
    """Normalize unsafe-sized or non-string inputs before feature extraction."""
    if value is None:
        return "", False
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    elif not isinstance(value, str):
        warnings.append(f"{label} was not text; it was converted to a string.")
        try:
            value = str(value)
        except Exception:
            return "", False
    truncated = len(value) > MAX_INPUT_CHARS
    if truncated:
        warnings.append(
            f"{label} exceeded {MAX_INPUT_CHARS:,} characters and was truncated for analysis."
        )
        value = value[:MAX_INPUT_CHARS]
    return clean_text(value), truncated


def _language_warning(text: str, label: str, warnings: list[str]) -> None:
    """Flag scripts poorly represented by the English-language skill taxonomy."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return
    non_ascii_ratio = sum(not character.isascii() for character in letters) / len(letters)
    if non_ascii_ratio >= 0.35:
        warnings.append(
            f"{label} contains substantial non-ASCII text; English-focused skill and "
            "qualification extraction may be incomplete."
        )


def _class_shap_values(
    values: object,
    class_index: int,
    class_count: int,
    feature_count: int,
) -> np.ndarray:
    """Normalize SHAP's supported multi-class array layouts to one feature vector."""
    if isinstance(values, list):
        array = np.asarray(values[class_index], dtype=float)
        if array.ndim == 2:
            return array[0]
        raise ValueError(f"Unexpected SHAP class-value shape: {array.shape}.")
    array = np.asarray(values, dtype=float)
    if array.ndim == 3 and array.shape == (1, feature_count, class_count):
        return array[0, :, class_index]
    if array.ndim == 3 and array.shape == (class_count, 1, feature_count):
        return array[class_index, 0, :]
    if array.ndim == 2 and array.shape == (1, feature_count):
        return array[0]
    raise ValueError(f"Unexpected SHAP value shape: {array.shape}.")


def _feature_value_text(
    name: str,
    value: float,
    features: pd.DataFrame | None = None,
) -> str:
    """Render a model feature as concise evidence instead of an opaque column name."""
    if name.startswith("missingindicator_"):
        source = name.removeprefix("missingindicator_").replace("_", " ")
        return f"{source} was {'not stated' if value else 'available'}"
    label = FEATURE_LABELS.get(name, name.replace("_", " "))
    if not np.isfinite(value):
        return f"{label} was unavailable"
    matched_count_fields = {
        "matched_mandatory_skill_count": (
            "missing_mandatory_skill_count",
            "mandatory",
        ),
        "matched_preferred_skill_count": (
            "missing_preferred_skill_count",
            "preferred",
        ),
    }
    if name in matched_count_fields:
        missing_name, skill_type = matched_count_fields[name]
        if features is not None and missing_name in features.columns:
            missing_count = features.iloc[0][missing_name]
            if pd.notna(missing_count):
                matched_count = int(round(value))
                total_count = matched_count + int(round(float(missing_count)))
                return (
                    f"Matched {matched_count} of {total_count} recognised "
                    f"{skill_type} skills"
                )
    if name == "mandatory_skill_coverage" and features is not None:
        matched_count = features.iloc[0].get("matched_mandatory_skill_count")
        missing_count = features.iloc[0].get("missing_mandatory_skill_count")
        if pd.notna(matched_count) and pd.notna(missing_count):
            matched = int(round(float(matched_count)))
            total = matched + int(round(float(missing_count)))
            return (
                f"Matched {matched} of {total} recognised mandatory skills; "
                f"{label} was {value:.0%}"
            )
    if name in {"missing_mandatory_skill_count", "missing_preferred_skill_count"}:
        skill_type = "mandatory" if name == "missing_mandatory_skill_count" else "preferred"
        count = int(round(value))
        noun = "skill" if count == 1 else "skills"
        verb = "was" if count == 1 else "were"
        return f"{count} {skill_type} {noun} {verb} not found"
    if name.endswith("_coverage") or name in {"skill_density", "tfidf_cosine"}:
        return f"{label} was {value:.0%}" if abs(value) <= 1 else f"{label} was {value:.2f}"
    if name.endswith("_count") or name in {
        "open_terms_missing",
        "resume_length_chars",
        "resume_length_words",
    }:
        return f"{label} was {int(round(value))}"
    if name == "experience_gap":
        if value < 0:
            return f"stated experience was {abs(value):g} years below the minimum"
        return f"stated experience was {value:g} years above the minimum"
    if name == "education_match":
        return "education met the stated level" if value >= 0.5 else "education was below the stated level"
    if name == "role_family_similarity":
        return f"role-family similarity was {value:.1f}"
    return f"{label} was {value:.2f}"


def _explanation(
    classifier_values: np.ndarray,
    names: np.ndarray,
    features: pd.DataFrame,
    classifier: Any,
    predicted_label: str,
) -> str:
    """Explain the rating with the tree classifier's largest signed SHAP values."""
    shap_result = _load_explainer()(classifier_values)
    shap_values = _class_shap_values(
        shap_result.values,
        list(classifier.classes_).index(predicted_label),
        len(classifier.classes_),
        len(names),
    )
    ranked = np.argsort(np.abs(shap_values))[::-1]
    signals = []
    for index in ranked:
        contribution = float(shap_values[index])
        if abs(contribution) < 1e-8:
            continue
        name = str(names[index])
        base_name = name.removeprefix("missingindicator_")
        if name.startswith("missingindicator_"):
            feature_value = float(classifier_values[0, index])
        elif base_name in features.columns:
            raw_feature = features.iloc[0][base_name]
            feature_value = float(raw_feature) if pd.notna(raw_feature) else float("nan")
        else:
            feature_value = float(classifier_values[0, index])
        direction = "supports" if contribution > 0 else "counts against"
        signals.append(f"{_feature_value_text(name, feature_value, features)} ({direction} this rating)")
        if len(signals) == 3:
            break
    if not signals:
        return (
            "The model found no strong individual feature signal. Treat the result cautiously "
            "and review the missing-information warnings."
        )
    return "The strongest tree-model signals were " + "; ".join(signals) + "."


def _importance_explanation(
    classifier: Any,
    names: np.ndarray,
    features: pd.DataFrame,
) -> str:
    """Keep useful model context available when optional SHAP computation fails."""
    importances = np.asarray(classifier.feature_importances_, dtype=float)
    if importances.size != len(names):
        raise ValueError("Random Forest importance count does not match feature names.")
    signals = []
    for index in np.argsort(importances)[::-1]:
        if importances[index] <= 0:
            continue
        name = str(names[index])
        base_name = name.removeprefix("missingindicator_")
        if name.startswith("missingindicator_"):
            evidence = "missing information was relevant"
        elif base_name in features.columns:
            value = features.iloc[0][base_name]
            evidence = _feature_value_text(
                name,
                float(value) if pd.notna(value) else float("nan"),
                features,
            )
        else:
            evidence = name.replace("_", " ")
        signals.append(f"{evidence} (global importance {importances[index]:.3f})")
        if len(signals) == 3:
            break
    if not signals:
        return "SHAP was unavailable and the model has no usable feature importances."
    return "SHAP was unavailable; the model globally relies most on " + "; ".join(signals) + "."


def _classifier_inputs(
    matcher: SavedMatcher,
    feature_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform precomputed features through the fitted imputer and scaler."""
    pipeline = matcher.estimator
    feature_transformer = pipeline.named_steps["features"]
    imputer = pipeline.named_steps["imputer"]
    values = imputer.transform(feature_values)
    scaler = pipeline.named_steps["scaler"]
    if scaler != "passthrough":
        values = scaler.transform(values)
    names = imputer.get_feature_names_out(feature_transformer.get_feature_names_out())
    return values, names


def _calibrated_probabilities(
    matcher: SavedMatcher,
    classifier_values: np.ndarray,
) -> np.ndarray:
    """Align the classifier output before applying its saved calibration."""
    classifier = matcher.estimator.named_steps["classifier"]
    raw = classifier.predict_proba(classifier_values)
    aligned = np.zeros((len(raw), len(LABELS)), dtype=float)
    for source_index, label in enumerate(classifier.classes_):
        aligned[:, LABELS.index(str(label))] = raw[:, source_index]
    return matcher.calibrator.predict_proba(aligned)


def _assess_experience(
    resume: str,
    required_years: float | None,
    requirement_not_stated: bool,
) -> tuple[dict[str, Any], bool]:
    """Compare only stated experience and preserve unknown candidate history."""
    candidate_years, candidate_missing = extract_years_of_experience(resume)
    if requirement_not_stated or required_years is None or candidate_missing:
        status = "unknown"
    else:
        status = "meets" if candidate_years >= required_years else "below"
    return (
        {
            "required_years": required_years if not requirement_not_stated else None,
            "candidate_years": candidate_years,
            "status": status,
        },
        candidate_missing,
    )


def _assess_qualification(
    resume: str,
    required_degree: str | None,
    requirement_not_stated: bool,
    job_description: str,
) -> tuple[dict[str, Any], bool]:
    """Compare normalized education levels without treating silence as a mismatch."""
    sections = split_resume_sections(resume)
    candidate, candidate_missing, in_progress = extract_education_details(
        sections["education"] or resume
    )
    note = None
    if requirement_not_stated:
        status = "unknown"
        required = None
    elif required_degree in {None, "none"}:
        status = "meets"
        required = "none"
    elif candidate_missing or candidate is None:
        status = "unknown"
        required = required_degree
        note = "Candidate education was not stated in the resume."
    elif in_progress and not re.search(
        r"\b(?:pursuing|currently enrolled|currently studying|final[- ]year|"
        r"degree in progress|ongoing study)\b",
        job_description,
        re.IGNORECASE,
    ):
        status = "unknown"
        required = required_degree
        note = (
            "The candidate's degree is in progress, but the job description does not "
            "state that ongoing study is accepted."
        )
    else:
        status = (
            "meets"
            if EDUCATION_RANK[candidate] >= EDUCATION_RANK[required_degree]
            else "below"
        )
        required = required_degree
        if in_progress and status == "meets":
            note = "The job description accepts candidates currently pursuing the degree."
    return (
        {
            "required": required,
            "candidate": candidate,
            "in_progress": in_progress,
            "status": status,
            "note": note,
        },
        candidate_missing,
    )


def _requirement_details(
    resume: str,
    jd: str,
    warnings: list[str],
    resume_skills: set[str],
    skills_missing: bool,
) -> tuple[list[str], list[str], list[str], dict[str, Any], dict[str, Any], int, bool]:
    """Separate confirmed skill gaps from candidate information the resume omits."""
    requirements = parse_job_description(jd)
    required_skills = set(requirements.mandatory_skills)
    required_skills.update(requirements.preferred_skills)
    open_terms = set(requirements.open_terms_mandatory)
    open_terms.update(requirements.open_terms_preferred)
    matched_open_terms = match_open_terms(resume, open_terms)
    matched = sorted(
        (resume_skills & required_skills) | matched_open_terms,
        key=str.casefold,
    )
    missing_mandatory_set = set(requirements.mandatory_skills) - resume_skills
    for alternatives in requirements.mandatory_skill_alternatives:
        if alternatives & resume_skills:
            missing_mandatory_set.difference_update(alternatives)
    missing_mandatory = (
        sorted(missing_mandatory_set, key=str.casefold)
        if not skills_missing and not requirements.mandatory_skills_not_stated
        else []
    )
    unverified: list[str] = []
    unverified.extend(
        f"{term} (not in the skill vocabulary and not found in the resume)"
        for term in sorted(open_terms - matched_open_terms, key=str.casefold)
    )
    if skills_missing:
        unverified.extend(
            f"{skill} (no recognized skill evidence in the resume)"
            for skill in sorted(requirements.mandatory_skills, key=str.casefold)
        )
    experience, experience_missing = _assess_experience(
        resume,
        requirements.min_experience_years,
        requirements.min_experience_not_stated,
    )
    if requirements.min_experience_years is not None and experience_missing:
        unverified.append(
            f"Minimum experience: {requirements.min_experience_years:g} years "
            "(candidate experience not stated)"
        )
    qualification, qualification_missing = _assess_qualification(
        resume,
        requirements.required_degree,
        requirements.required_degree_not_stated,
        jd,
    )
    if (
        not requirements.required_degree_not_stated
        and requirements.required_degree not in {None, "none"}
        and (qualification_missing or qualification["status"] == "unknown")
    ):
        unverified.append(
            f"Education: {requirements.required_degree} required "
            f"({qualification['note'] or 'candidate education could not be verified'})"
        )
    if skills_missing and required_skills:
        warnings.append(
            "No supported skills were extracted from the resume; mandatory skill gaps are "
            "reported as unverified, not confirmed absent."
        )
    elif resume and skills_missing:
        warnings.append(
            "No supported skills were extracted from the resume; skill evidence may be incomplete."
        )
    if jd and not required_skills and not open_terms:
        warnings.append(
            "No supported mandatory or preferred skills were extracted from the job description; "
            "skill matching may be incomplete."
        )
    elif jd and not required_skills and open_terms and len(matched_open_terms) < len(open_terms):
        warnings.append(
            "No recognized taxonomy skills were extracted; open-vocabulary skill matching may be incomplete."
        )
    requirement_term_count = len(required_skills | open_terms)
    if requirement_term_count and len(open_terms) / requirement_term_count > 0.3:
        warnings.append(
            "More than 30% of job-description requirement terms are outside the skill vocabulary."
        )
    if (
        not required_skills
        and (not open_terms or len(matched_open_terms) < len(open_terms))
        and re.search(r"\b(?:skills?|technologies|tools?)\b", jd, re.I)
    ):
        unverified.append("Job-description skills could not be mapped to the supported taxonomy")
    return (
        matched,
        missing_mandatory,
        unverified,
        experience,
        qualification,
        len(open_terms),
        not bool(required_skills),
    )


def extract_resume_pdf(pdf_bytes: bytes) -> tuple[str | None, bool]:
    """Extract uploaded PDF bytes in memory and report parse failure without raising."""
    try:
        import pdfplumber
        from pdfplumber.utils.exceptions import PdfminerException
        from pdfminer.pdfparser import PDFException
    except ImportError as error:
        LOGGER.warning("PDF parsing unavailable: %s", error)
        return None, True
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
    except (OSError, ValueError, PDFException, PdfminerException) as error:
        LOGGER.warning("Could not extract uploaded PDF text: %s", error)
        return None, True
    text = clean_text("\n\n".join(pages))
    if not text:
        LOGGER.warning("Uploaded PDF contains no extractable text.")
        return None, True
    return text, False


def _predict(resume: object, job_description: object) -> dict[str, Any]:
    """Return a calibrated match plus transparent evidence and explicit unknowns."""
    warnings: list[str] = []
    resume_text, resume_truncated = _input_text(resume, "Resume", warnings)
    jd_text, jd_truncated = _input_text(job_description, "Job description", warnings)
    if not resume_text:
        warnings.append("Resume text is empty.")
    elif len(resume_text) < SHORT_RESUME_CHARS:
        warnings.append("Resume text is very short; extracted evidence may be incomplete.")
    if not jd_text:
        warnings.append("Job description is empty.")
    elif len(jd_text) < SHORT_JOB_DESCRIPTION_CHARS:
        warnings.append("Job description is very short; extracted requirements may be incomplete.")
    _language_warning(resume_text, "Resume", warnings)
    _language_warning(jd_text, "Job description", warnings)

    pair = pd.DataFrame([{"resume_text": resume_text, "jd_text": jd_text}])
    matcher = _load_model()
    feature_transformer = matcher.estimator.named_steps["features"]
    feature_values = feature_transformer.transform(pair)
    feature_frame = pd.DataFrame(
        feature_values,
        columns=feature_transformer.get_feature_names_out(),
    )
    classifier_values, feature_names = _classifier_inputs(matcher, feature_values)
    probabilities = _calibrated_probabilities(matcher, classifier_values)[0]
    class_index = int(np.argmax(probabilities))
    suitability = LABELS[class_index]
    confidence = float(probabilities[class_index])
    raw_score = float(np.dot(probabilities, matcher.class_score_means))
    score = _clip_score(raw_score, suitability)

    classifier = matcher.estimator.named_steps["classifier"]
    try:
        explanation = _explanation(
            classifier_values,
            feature_names,
            feature_frame,
            classifier,
            suitability,
        )
    except Exception as error:
        LOGGER.exception("SHAP explanation failed; using tree-model feature importances.")
        explanation = _importance_explanation(classifier, feature_names, feature_frame)
        warnings.append(
            "SHAP explanation failed; a global tree-model feature-importance explanation "
            f"was used ({type(error).__name__})."
        )

    resume_skills, resume_skills_missing = extract_skills(resume_text)
    (
        matched,
        missing_mandatory,
        unverified,
        experience,
        qualification,
        unrecognised_jd_term_count,
        job_skills_missing,
    ) = _requirement_details(
        resume_text,
        jd_text,
        warnings,
        resume_skills,
        resume_skills_missing,
    )
    if unrecognised_jd_term_count:
        term_word = "term" if unrecognised_jd_term_count == 1 else "terms"
        explanation += (
            f" The job description includes {unrecognised_jd_term_count} unrecognised "
            f"JD {term_word} outside the skill vocabulary; these are unverified, "
            "not confirmed mismatches."
        )
    reliability_notes = []
    if not resume_text:
        reliability_notes.append("Resume text is empty.")
    elif len(resume_text) < SHORT_RESUME_CHARS:
        reliability_notes.append("Resume text is very short.")
    if not jd_text:
        reliability_notes.append("Job description is empty.")
    elif len(jd_text) < SHORT_JOB_DESCRIPTION_CHARS:
        reliability_notes.append("Job description is very short.")
    if resume_skills_missing and job_skills_missing:
        reliability_notes.append("No supported skills were extracted from either input.")
    if resume_truncated or jd_truncated:
        reliability_notes.append("At least one input was truncated to the analysis limit.")
    if confidence < matcher.uncertain_threshold:
        warnings.append(
            f"Low model confidence ({confidence:.0%}); treat this prediction as uncertain."
        )
    if not resume_text or not jd_text:
        warnings.append("A suitability score from incomplete input is not reliable.")

    return {
        "score": score,
        "raw_score": raw_score,
        "suitability": suitability,
        "confidence": confidence,
        "matched_skills": matched,
        "missing_mandatory_skills": missing_mandatory,
        "unverified_requirements": unverified,
        "experience_assessment": experience,
        "qualification_assessment": qualification,
        "explanation": explanation,
        "warnings": list(dict.fromkeys(warnings)),
        "reliable": not reliability_notes,
        "reliability_notes": reliability_notes,
    }


def _failed_prediction(error: Exception) -> dict[str, Any]:
    """Return a visible non-reliable result when inference cannot complete."""
    LOGGER.exception("Prediction failed.")
    detail = f"{type(error).__name__}: {error}"
    return {
        "score": 50,
        "raw_score": 50.0,
        "suitability": "Partially Suitable",
        "confidence": 0.0,
        "matched_skills": [],
        "missing_mandatory_skills": [],
        "unverified_requirements": [],
        "experience_assessment": {
            "required_years": None,
            "candidate_years": None,
            "status": "unknown",
        },
        "qualification_assessment": {
            "required": None,
            "candidate": None,
            "in_progress": False,
            "status": "unknown",
            "note": "Qualification assessment could not be completed.",
        },
        "explanation": "No prediction was available because inference failed.",
        "warnings": [
            "Prediction failed; the neutral score is a placeholder, not a result "
            f"({detail})."
        ],
        "reliable": False,
        "reliability_notes": ["Prediction could not be completed."],
    }


def predict(resume: object, job_description: object) -> dict[str, Any]:
    """Always return the documented JSON shape and surface inference failures."""
    try:
        return _predict(resume, job_description)
    except Exception as error:
        return _failed_prediction(error)
