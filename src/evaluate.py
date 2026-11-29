"""Evaluate the trained matcher, inspect its errors, and quantify targeted fixes."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, learning_curve

from src.features import load_pair_texts
from src.preprocess import (
    clean_text,
    extract_role_family,
    extract_skills,
    split_resume_sections,
)
from src.skills_taxonomy import ALIASES, SKILL_TAXONOMY
from src.train import (
    LABELS,
    PROJECT_ROOT,
    SEED,
    SavedMatcher,
    _aligned_probabilities,
    _calibration_error,
    _clip_score,
    _markdown_table,
)
from src.sanity_checks import _fit_and_measure_folds, _label_shuffle_check


LOGGER = logging.getLogger(__name__)
LEARNING_FOLDS = 3
LEARNING_SIZES = np.asarray([0.25, 0.5, 0.75, 1.0])
NOISE_MARKERS = (
    "strategic thinker",
    "results-driven",
    "fast learner",
    "cross-functional",
)
FEATURES_FOR_CASES = (
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "resume_skills_missing",
    "role_family_similarity",
    "experience_gap",
    "experience_missing",
    "education_match",
    "education_missing",
    "keyword_stuffing_indicator",
    "skill_density",
)


def _probabilities(matcher: SavedMatcher, pairs: pd.DataFrame) -> np.ndarray:
    """Return calibrated class probabilities in the shared label order."""
    raw = _aligned_probabilities(matcher.estimator, pairs)
    return matcher.calibrator.predict_proba(raw)


def _score_predictions(matcher: SavedMatcher, probabilities: np.ndarray) -> np.ndarray:
    """Convert calibrated classes to scores using only the fitted training means."""
    return probabilities @ matcher.class_score_means


def _score_band_label(score: float) -> str:
    """Translate a score into the documented 0–44, 45–69, or 70–100 band."""
    if score < 45:
        return "Unsuitable"
    if score < 70:
        return "Partially Suitable"
    return "Suitable"


def _clip_scores(raw_scores: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Apply the same predicted-class score bands as the public prediction API."""
    return np.asarray(
        [
            _clip_score(float(score), str(label))
            for score, label in zip(raw_scores, labels)
        ],
        dtype=int,
    )


def _score_band_disagreements(scores: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Flag scores whose class band conflicts with the probability-selected label."""
    return np.asarray(
        [
            _score_band_label(float(score)) != str(label)
            for score, label in zip(scores, labels)
        ],
        dtype=bool,
    )


def _metrics(matcher: SavedMatcher, pairs: pd.DataFrame) -> dict[str, Any]:
    """Measure classification, score, ranking, and calibration quality on one split."""
    probabilities = _probabilities(matcher, pairs)
    actual = pairs["label"].to_numpy()
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    raw_score_prediction = _score_predictions(matcher, probabilities)
    clipped_score_prediction = _clip_scores(raw_score_prediction, predicted)
    score_band_disagreements = _score_band_disagreements(
        raw_score_prediction,
        predicted,
    )
    clipped_band_disagreements = _score_band_disagreements(
        clipped_score_prediction,
        predicted,
    )
    class_ids = np.asarray([LABELS.index(label) for label in actual])
    class_f1 = precision_recall_fscore_support(
        actual,
        predicted,
        labels=LABELS,
        zero_division=0,
    )
    try:
        score_correlation = float(
            spearmanr(pairs["score"], raw_score_prediction).statistic
        )
        clipped_score_correlation = float(
            spearmanr(pairs["score"], clipped_score_prediction).statistic
        )
    except (ValueError, FloatingPointError):
        score_correlation = float("nan")
        clipped_score_correlation = float("nan")
    return {
        "probabilities": probabilities,
        "predicted": predicted,
        "score_prediction": raw_score_prediction,
        "raw_score_prediction": raw_score_prediction,
        "clipped_score_prediction": clipped_score_prediction,
        "macro_f1": float(
            f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "score_mae": float(
            np.mean(np.abs(pairs["score"].to_numpy() - raw_score_prediction))
        ),
        "score_spearman": score_correlation,
        "clipped_score_mae": float(
            np.mean(np.abs(pairs["score"].to_numpy() - clipped_score_prediction))
        ),
        "clipped_score_spearman": clipped_score_correlation,
        "score_band_disagreement_count": int(score_band_disagreements.sum()),
        "score_band_disagreement_rate": float(score_band_disagreements.mean()),
        "clipped_score_band_disagreement_count": int(clipped_band_disagreements.sum()),
        "clipped_score_band_disagreement_rate": float(clipped_band_disagreements.mean()),
        "calibration_error": _calibration_error(probabilities, actual),
        "roc_auc_ovr": float(
            roc_auc_score(
                class_ids,
                probabilities,
                labels=np.arange(len(LABELS)),
                multi_class="ovr",
                average="macro",
            )
        ),
        "per_class": pd.DataFrame(
            {
                "class": LABELS,
                "precision": class_f1[0],
                "recall": class_f1[1],
                "f1": class_f1[2],
                "support": class_f1[3],
            }
        ),
        "confusion": confusion_matrix(actual, predicted, labels=LABELS),
    }


def _calibration_plot(
    results: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> Path:
    """Plot one-vs-rest reliability curves for both held-out splits."""
    figure, axes = plt.subplots(1, len(results), figsize=(13, 5), squeeze=False)
    colors = ("#4c78a8", "#f58518", "#54a24b")
    for axis, (split, result) in zip(axes[0], results.items()):
        probabilities = result["probabilities"]
        actual = np.asarray([LABELS.index(label) for label in result["actual"]])
        axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Ideal")
        for class_index, label in enumerate(LABELS):
            confidence = probabilities[:, class_index]
            observed = actual == class_index
            mean_predicted: list[float] = []
            observed_rate: list[float] = []
            edges = np.linspace(0, 1, 11)
            for bin_index in range(len(edges) - 1):
                selected = (confidence >= edges[bin_index]) & (
                    confidence <= edges[bin_index + 1]
                    if bin_index == len(edges) - 2
                    else confidence < edges[bin_index + 1]
                )
                if selected.any():
                    mean_predicted.append(float(confidence[selected].mean()))
                    observed_rate.append(float(observed[selected].mean()))
            axis.plot(
                mean_predicted,
                observed_rate,
                marker="o",
                color=colors[class_index],
                label=label,
            )
        axis.set(
            title=split.replace("_", " "),
            xlabel="Mean predicted probability",
            ylabel="Observed class frequency",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        axis.legend(fontsize=8)
    figure.suptitle("One-vs-rest calibration curves")
    figure.tight_layout()
    destination = figures_dir / "evaluation_calibration.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def _learning_curve(
    matcher: SavedMatcher,
    train: pd.DataFrame,
    reports_dir: Path,
) -> tuple[pd.DataFrame, Path]:
    """Fit fold-local learning curves with job-description-grouped validation."""
    sizes, train_scores, validation_scores = learning_curve(
        estimator=matcher.estimator,
        X=train,
        y=train["label"],
        groups=train["jd_id"],
        train_sizes=LEARNING_SIZES,
        cv=GroupKFold(n_splits=LEARNING_FOLDS),
        scoring="f1_macro",
        n_jobs=1,
        shuffle=False,
        error_score="raise",
    )
    summary = pd.DataFrame(
        {
            "training_rows": sizes,
            "train_macro_f1": train_scores.mean(axis=1),
            "train_std": train_scores.std(axis=1, ddof=1),
            "validation_macro_f1": validation_scores.mean(axis=1),
            "validation_std": validation_scores.std(axis=1, ddof=1),
        }
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.errorbar(
        sizes,
        train_scores.mean(axis=1),
        yerr=train_scores.std(axis=1, ddof=1),
        marker="o",
        capsize=3,
        label="Training",
    )
    axis.errorbar(
        sizes,
        validation_scores.mean(axis=1),
        yerr=validation_scores.std(axis=1, ddof=1),
        marker="o",
        capsize=3,
        label="Grouped validation",
    )
    axis.set(
        title="Learning curve (GroupKFold by job description)",
        xlabel="Training rows",
        ylabel="Macro-F1",
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    destination = reports_dir / "figures" / "evaluation_learning_curve.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return summary, destination


def _seniority(job_description: str) -> str:
    """Extract only the explicit posting level instead of inferring it from a resume."""
    cleaned = clean_text(job_description)
    explicit = re.search(
        r"\b(?:seniority|level)\s*:\s*(entry|associate|mid[- ]level|senior|lead)\b",
        cleaned,
        re.IGNORECASE,
    )
    text = explicit.group(1) if explicit else " ".join(cleaned.split()[:18])
    normalized = text.casefold().replace(" ", "-")
    for level in ("mid-level", "entry", "associate", "senior", "lead"):
        if level in normalized:
            return level.title()
    return "Unstated"


def _resume_quality(features: pd.DataFrame, resume_text: str) -> str:
    """Separate missing evidence from noisy claims using visible fields only."""
    if (
        not resume_text.strip()
        or features["experience_missing"] >= 1
        or features["education_missing"] >= 1
        or features["resume_skills_missing"] >= 1
    ):
        return "Missing-info"
    lowered = resume_text.casefold()
    has_buzzword = any(marker in lowered for marker in NOISE_MARKERS)
    stuffing = features["keyword_stuffing_indicator"]
    if has_buzzword or (pd.notna(stuffing) and stuffing >= 0.6):
        return "Noisy"
    return "Clean"


def _performance_by(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Calculate class-balanced performance within each descriptive cohort."""
    rows = []
    for key, group in frame.groupby(list(group_columns), dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                **dict(zip(group_columns, values)),
                "n": len(group),
                "macro_f1": f1_score(
                    group["label"],
                    group["prediction"],
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    group["label"], group["prediction"]
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(list(group_columns)).reset_index(drop=True)


def _legacy_first_family(text: str) -> str | None:
    """Recreate the old first-mention rule to measure the transition-parser fix."""
    matches = []
    for family in SKILL_TAXONOMY:
        match = re.search(
            rf"(?<![a-z0-9]){re.escape(family)}(?![a-z0-9])",
            clean_text(text),
            re.IGNORECASE,
        )
        if match:
            matches.append((match.start(), -len(family), family))
    return min(matches)[2] if matches else None


def _fix_specific_checks(
    pairs: pd.DataFrame,
) -> dict[str, Any]:
    """Measure the two extraction changes against their prior behavior."""
    transition_pattern = re.compile(
        r"\b(?:transitioning|switching|moving)\s+from\s+.+?\s+into\s+([^;,.]+)",
        re.IGNORECASE,
    )
    unique_resumes = pairs.drop_duplicates("resume_id").copy()
    transition_cases = []
    for _, row in unique_resumes.iterrows():
        match = transition_pattern.search(row["resume_text"])
        if not match:
            continue
        destination = match.group(1)
        expected = next(
            (
                family
                for family in sorted(SKILL_TAXONOMY, key=len, reverse=True)
                if re.search(
                    rf"(?<![a-z0-9]){re.escape(family)}(?![a-z0-9])",
                    destination,
                    re.IGNORECASE,
                )
            ),
            None,
        )
        if expected:
            transition_cases.append(
                (
                    expected,
                    _legacy_first_family(row["resume_text"]),
                    extract_role_family(row["resume_text"])[0],
                )
            )

    project_ratios_before: list[float] = []
    project_ratios_after: list[float] = []
    for _, row in unique_resumes.iterrows():
        sections = split_resume_sections(row["resume_text"])
        if not sections["projects"] or not sections["skills"]:
            continue
        listed, listed_missing = extract_skills(sections["skills"])
        if listed_missing or not listed:
            continue
        experience_skills, _ = extract_skills(sections["experience"])
        project_skills, _ = extract_skills(sections["projects"])
        before = 1 - len(listed & experience_skills) / len(listed)
        after = 1 - len(listed & (experience_skills | project_skills)) / len(listed)
        project_ratios_before.append(before)
        project_ratios_after.append(after)

    return {
        "transition_count": len(transition_cases),
        "transition_before_accuracy": (
            float(np.mean([old == expected for expected, old, _ in transition_cases]))
            if transition_cases
            else float("nan")
        ),
        "transition_after_accuracy": (
            float(np.mean([new == expected for expected, _, new in transition_cases]))
            if transition_cases
            else float("nan")
        ),
        "project_resume_count": len(project_ratios_before),
        "project_stuffing_before": (
            float(np.mean(project_ratios_before)) if project_ratios_before else float("nan")
        ),
        "project_stuffing_after": (
            float(np.mean(project_ratios_after)) if project_ratios_after else float("nan")
        ),
    }


def _alias_was_missed(resume_text: str) -> bool:
    """Identify a visible taxonomy alias whose canonical skill was not extracted."""
    extracted, _ = extract_skills(resume_text)
    text = clean_text(resume_text)
    for alias, canonical in ALIASES.items():
        left_boundary = r"(?<![a-z0-9.])" if alias in {"js", "ts"} else r"(?<![a-z0-9])"
        canonical_present = any(
            re.search(
                rf"(?<![a-z0-9]){re.escape(canonical)}(?![a-z0-9])",
                skill,
                re.IGNORECASE,
            )
            for skill in extracted
        )
        if re.search(
            rf"{left_boundary}{re.escape(alias)}(?![a-z0-9])",
            text,
            re.IGNORECASE,
        ) and not canonical_present:
            return True
    return False


def _root_cause(row: pd.Series) -> tuple[str, str]:
    """Assign a transparent evidence-based triage category and measurable proposal."""
    predicted_from_score = (
        "Suitable"
        if row["score"] >= 70
        else "Partially Suitable"
        if row["score"] >= 45
        else "Unsuitable"
    )
    if _alias_was_missed(row["resume_text"]):
        return (
            "Alias missed",
            "Add a regression test for the displayed alias and require 100% extraction of that "
            "alias in the fixture before changing the fuzzy threshold.",
        )
    if predicted_from_score != row["label"] and row["prediction"] == predicted_from_score:
        return (
            "Label noise",
            "Audit the score/class disagreement cohort and report its macro-F1 separately; do not "
            "overwrite labels from the noisy score without reviewing the documented perturbation.",
        )
    if (
        row["experience_missing"] == 1
        or row["education_missing"] == 1
        or row["resume_skills_missing"] == 1
    ):
        return (
            "Missing info",
            "Keep this cohort separate and track its macro-F1 plus extraction-missing rate; reject "
            "any change that converts unknown evidence into a confirmed mismatch.",
        )
    stuffing = row["keyword_stuffing_indicator"]
    if pd.notna(stuffing) and stuffing >= 0.6:
        return (
            "Keyword stuffing",
            "Compare error rate for listed skills with and without experience/project mentions; "
            "verify the contextual-skill indicator on at least 100 held-out resumes.",
        )
    return (
        "Extraction failure",
        "Add this exact resume/JD pair as a parser fixture and measure the implicated feature's "
        "extraction rate before and after the parser change.",
    )


def _error_cases(
    pairs: pd.DataFrame,
    features: pd.DataFrame,
    probabilities: np.ndarray,
) -> list[dict[str, Any]]:
    """Select eight high-confidence errors while covering distinct root-cause clues."""
    frame = pairs.copy()
    frame["prediction"] = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    frame["confidence"] = probabilities.max(axis=1)
    for column in FEATURES_FOR_CASES:
        frame[column] = features[column].to_numpy()
    errors = frame.loc[frame["prediction"] != frame["label"]].sort_values(
        "confidence", ascending=False
    )
    categorized: dict[str, list[dict[str, Any]]] = {}
    for _, row in errors.iterrows():
        category, proposal = _root_cause(row)
        features_text = {
            feature: (
                "unknown"
                if pd.isna(row[feature])
                else round(float(row[feature]), 3)
            )
            for feature in FEATURES_FOR_CASES
        }
        item = {
            "pair_id": row["pair_id"],
            "split": row["split"],
            "family": row["job_family"],
            "true": row["label"],
            "prediction": row["prediction"],
            "confidence": float(row["confidence"]),
            "score": int(row["score"]),
            "category": category,
            "proposal": proposal,
            "features": features_text,
            "resume": " ".join(row["resume_text"].split())[:280],
            "jd": " ".join(row["jd_text"].split())[:220],
        }
        categorized.setdefault(category, []).append(item)

    selected = []
    for category in (
        "Alias missed",
        "Label noise",
        "Missing info",
        "Keyword stuffing",
        "Extraction failure",
    ):
        if categorized.get(category):
            selected.append(categorized[category][0])
    remaining = [
        item
        for items in categorized.values()
        for item in items[1:] if items
    ]
    remaining.sort(key=lambda item: item["confidence"], reverse=True)
    selected.extend(remaining[: max(0, 8 - len(selected))])
    if len(selected) < 8:
        raise ValueError(
            f"Only {len(selected)} misclassified cases were available; at least eight are required."
        )
    return selected[:8]


def _read_baseline_metrics(
    path: Path | None,
    model_name: str,
) -> tuple[str, dict[str, dict[str, float]]] | None:
    """Read archived v1 held-out metrics for a version comparison."""
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Before-fix experiment log not found: {path}")
    frame = pd.read_csv(path)
    selected_name = model_name
    selected = frame.loc[
        (frame["model"] == selected_name)
        & frame["split"].isin(["test", "test_unseen_family"])
    ]
    if selected.empty:
        cv = frame.loc[
            (frame["split"] == "group_cv") & (frame["feature_set"] == "all_features")
        ].groupby("model")["macro_f1"].mean()
        if cv.empty:
            raise ValueError(f"No grouped model results found in baseline log: {path}")
        selected_name = str(cv.idxmax())
        selected = frame.loc[
            (frame["model"] == selected_name)
            & frame["split"].isin(["test", "test_unseen_family"])
        ]
    result = {}
    for split in ("test", "test_unseen_family"):
        row = selected.loc[selected["split"] == split]
        if not row.empty:
            result[split] = {
                "macro_f1": float(row.iloc[0]["macro_f1"]),
                "balanced_accuracy": float(row.iloc[0]["balanced_accuracy"]),
                "score_mae": float(row.iloc[0]["score_mae"]),
            }
    return selected_name, result


def _render_cases(cases: Sequence[dict[str, Any]]) -> list[str]:
    """Keep snippets readable while preserving the exact pair and evidence."""
    lines = []
    for index, case in enumerate(cases, start=1):
        resume = case["resume"].replace("|", "&#124;")
        jd = case["jd"].replace("|", "&#124;")
        lines.extend(
            [
                f"### {index}. `{case['pair_id']}` — {case['category']}",
                "",
                f"- Split/family: `{case['split']}` / {case['family']}",
                f"- True label: **{case['true']}**; prediction: **{case['prediction']}** "
                f"(confidence {case['confidence']:.3f}); score: {case['score']}.",
                f"- Features: `{case['features']}`",
                f"- Resume snippet: “{resume}”",
                f"- JD snippet: “{jd}”",
                f"- Measurable proposal: {case['proposal']}",
                "",
            ]
        )
    return lines


def run_evaluation(
    *,
    data_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    baseline_log: str | Path | None = None,
) -> Path:
    """Evaluate both hold-outs and write reproducible diagnostic figures and findings."""
    root = PROJECT_ROOT
    data_path = Path(data_dir) if data_dir is not None else root / "data"
    report_path = Path(reports_dir) if reports_dir is not None else root / "reports"
    model_path = Path(models_dir) if models_dir is not None else root / "models"
    artifact_path = model_path / "best_model.joblib"
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Trained model is missing: {artifact_path}. Run `python -m src.train` first."
        )
    matcher = joblib.load(artifact_path)
    if not isinstance(matcher, SavedMatcher):
        raise TypeError("best_model.joblib does not contain a SavedMatcher artifact.")

    raw_pairs = pd.read_csv(data_path / "pairs.csv")
    train = load_pair_texts(
        raw_pairs.loc[raw_pairs["split"] == "train"].reset_index(drop=True),
        data_path,
    )
    test = load_pair_texts(
        raw_pairs.loc[raw_pairs["split"] == "test"].reset_index(drop=True),
        data_path,
    )
    unseen = load_pair_texts(
        raw_pairs.loc[raw_pairs["split"] == "test_unseen_family"].reset_index(drop=True),
        data_path,
    )
    if train.empty or test.empty or unseen.empty:
        raise ValueError("Evaluation requires non-empty train, test, and unseen-family splits.")

    report_path.mkdir(parents=True, exist_ok=True)
    figures_dir = report_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    test_metrics = _metrics(matcher, test)
    unseen_metrics = _metrics(matcher, unseen)
    metrics_by_split = {"test": test_metrics, "test_unseen_family": unseen_metrics}
    for name, split_pairs in (("test", test), ("test_unseen_family", unseen)):
        metrics_by_split[name]["actual"] = split_pairs["label"].to_numpy()
    calibration_figure = _calibration_plot(metrics_by_split, figures_dir)

    learning_summary, learning_figure = _learning_curve(matcher, train, report_path)
    log_path = report_path / "experiment_log.csv"
    if not log_path.is_file():
        raise FileNotFoundError(f"Experiment log is missing: {log_path}. Run `src.train` first.")
    experiment_log = pd.read_csv(log_path)
    model_gaps = (
        experiment_log.loc[
            (experiment_log["split"] == "group_cv")
            & (experiment_log["feature_set"] == "all_features")
        ]
        .groupby("model")
        .agg(
            train_macro_f1=("train_macro_f1", "mean"),
            validation_macro_f1=("macro_f1", "mean"),
            mean_gap=("train_val_gap", "mean"),
            validation_std=("macro_f1", "std"),
        )
        .reset_index()
    )

    all_holdouts = pd.concat([test, unseen], ignore_index=True)
    combined_results = _metrics(matcher, all_holdouts)
    predicted = combined_results["predicted"]
    feature_transformer = matcher.estimator.named_steps["features"]
    feature_values = feature_transformer.transform(all_holdouts)
    feature_frame = pd.DataFrame(
        feature_values,
        columns=feature_transformer.get_feature_names_out(),
    )
    scored = all_holdouts.copy()
    scored["prediction"] = predicted
    for feature in feature_frame.columns:
        scored[feature] = feature_frame[feature].to_numpy()
    scored["seniority"] = scored["jd_text"].map(_seniority)
    scored["resume_quality"] = [
        _resume_quality(feature_frame.iloc[index], row["resume_text"])
        for index, (_, row) in enumerate(scored.iterrows())
    ]
    family_performance = _performance_by(scored, ["split", "job_family"])
    seniority_performance = _performance_by(scored, ["split", "seniority"])
    quality_performance = _performance_by(scored, ["split", "resume_quality"])
    unseen_family_performance = _performance_by(
        scored.loc[scored["split"] == "test_unseen_family"],
        ["job_family"],
    )
    error_probabilities = np.vstack(
        [test_metrics["probabilities"], unseen_metrics["probabilities"]]
    )
    errors = _error_cases(scored, feature_frame, error_probabilities)

    unique_resumes = scored.drop_duplicates("resume_id")
    fix_checks = _fix_specific_checks(unique_resumes)

    group_splits = list(
        GroupKFold(n_splits=5).split(train, train["label"], groups=train["jd_id"])
    )
    random_splits = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(train))
    group_scores, group_exposure, _ = _fit_and_measure_folds(
        matcher.estimator, train, group_splits
    )
    random_scores, random_exposure, _ = _fit_and_measure_folds(
        matcher.estimator, train, random_splits
    )
    shuffled_scores = _label_shuffle_check(matcher.estimator, train, group_splits)
    majority_label = train["label"].mode().iloc[0]
    majority_prediction = np.repeat(majority_label, len(test))
    majority_f1 = float(
        f1_score(test["label"], majority_prediction, labels=LABELS, average="macro", zero_division=0)
    )
    majority_accuracy = float(accuracy_score(test["label"], majority_prediction))

    baseline_result = _read_baseline_metrics(
        Path(baseline_log) if baseline_log is not None else None,
        matcher.model_name,
    )
    before_model_name, before_metrics = baseline_result if baseline_result is not None else (
        matcher.model_name,
        None,
    )
    after_holdout = {
        "test": test_metrics,
        "test_unseen_family": unseen_metrics,
    }
    if before_metrics is None:
        fix_impact = None
    else:
        fix_impact = pd.DataFrame(
            [
                {
                    "split": split,
                    "before_macro_f1": values["macro_f1"],
                    "after_macro_f1": after_holdout[split]["macro_f1"],
                    "delta_macro_f1": after_holdout[split]["macro_f1"] - values["macro_f1"],
                    "before_balanced_accuracy": values["balanced_accuracy"],
                    "after_balanced_accuracy": after_holdout[split]["balanced_accuracy"],
                    "before_score_mae": values["score_mae"],
                    "after_score_mae": after_holdout[split]["score_mae"],
                }
                for split, values in before_metrics.items()
            ]
        )

    report_path.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model evaluation",
        "",
        f"Selected model: **{matcher.model_name}**. The report evaluates the regular held-out test "
        "set and the separate unseen-family hold-out; neither is used for model selection.",
        "",
        "## Held-out evaluation metrics",
        "",
        "Raw scores are the unclipped calibrated-probability expectation. Displayed scores are "
        "rounded to integers and clipped to the predicted class band (0–44, 45–69, or 70–100).",
        "",
    ]
    for split, result in metrics_by_split.items():
        lines.extend(
            [
                f"### {split.replace('_', ' ').title()}",
                "",
                f"- Macro-F1: **{result['macro_f1']:.3f}**",
                f"- Balanced accuracy: **{result['balanced_accuracy']:.3f}**",
                f"- Accuracy: **{result['accuracy']:.3f}**",
                f"- Raw-score MAE before clipping: **{result['score_mae']:.2f}**",
                f"- Raw-score Spearman before clipping: **{result['score_spearman']:.3f}**",
                f"- Displayed-score MAE after clipping: **{result['clipped_score_mae']:.2f}**",
                f"- Displayed-score Spearman after clipping: "
                f"**{result['clipped_score_spearman']:.3f}**",
                f"- Score-band disagreement before clipping: "
                f"**{result['score_band_disagreement_count']} / {len(result['predicted'])} "
                f"({result['score_band_disagreement_rate']:.1%})**",
                f"- Score-band disagreement after clipping: "
                f"**{result['clipped_score_band_disagreement_count']} / {len(result['predicted'])} "
                f"({result['clipped_score_band_disagreement_rate']:.1%})**",
                f"- Multiclass ROC-AUC (OvR macro): **{result['roc_auc_ovr']:.3f}**",
                f"- Top-label expected calibration error: **{result['calibration_error']:.3f}**",
                "",
                _markdown_table(
                    result["per_class"].assign(
                        precision=result["per_class"]["precision"].map(
                            lambda value: f"{value:.3f}"
                        ),
                        recall=result["per_class"]["recall"].map(lambda value: f"{value:.3f}"),
                        f1=result["per_class"]["f1"].map(lambda value: f"{value:.3f}"),
                        support=result["per_class"]["support"].map(str),
                    ).rename(
                        columns={
                            "class": "Class",
                            "precision": "Precision",
                            "recall": "Recall",
                            "f1": "F1",
                            "support": "Support",
                        }
                    ),
                    floatfmt=".3f",
                ),
                "",
                "Confusion matrix (rows are actual; columns are predicted):",
                "",
                _markdown_table(
                    pd.DataFrame(
                        result["confusion"],
                        index=LABELS,
                        columns=LABELS,
                    ).rename_axis("Actual").reset_index(),
                    floatfmt=".0f",
                ),
                "",
            ]
        )
    lines.extend(
        [
            f"Calibration curves: [evaluation_calibration.png](figures/{calibration_figure.name})",
            "",
            "## Learning curve and over/underfitting",
            "",
            "Learning-curve scores use a three-fold GroupKFold on training `jd_id` groups; the "
            "feature vectorizer, imputer, and model are refit inside every fold and training size.",
            "",
            _markdown_table(
                learning_summary.assign(
                    train_macro_f1=learning_summary["train_macro_f1"].map(
                        lambda value: f"{value:.3f}"
                    ),
                    train_std=learning_summary["train_std"].map(lambda value: f"{value:.3f}"),
                    validation_macro_f1=learning_summary["validation_macro_f1"].map(
                        lambda value: f"{value:.3f}"
                    ),
                    validation_std=learning_summary["validation_std"].map(
                        lambda value: f"{value:.3f}"
                    ),
                ),
                floatfmt=".3f",
            ),
            "",
            f"Learning curve: [evaluation_learning_curve.png](figures/{learning_figure.name})",
            "",
            "Train–validation comparison from the five grouped outer folds:",
            "",
            _markdown_table(
                model_gaps.assign(
                    train_macro_f1=model_gaps["train_macro_f1"].map(lambda value: f"{value:.3f}"),
                    validation_macro_f1=model_gaps["validation_macro_f1"].map(
                        lambda value: f"{value:.3f}"
                    ),
                    mean_gap=model_gaps["mean_gap"].map(lambda value: f"{value:+.3f}"),
                    validation_std=model_gaps["validation_std"].map(
                        lambda value: f"{value:.3f}"
                    ),
                ).rename(
                    columns={
                        "model": "Model",
                        "train_macro_f1": "Train macro-F1",
                        "validation_macro_f1": "Validation macro-F1",
                        "mean_gap": "Train minus validation",
                        "validation_std": "Validation fold std",
                    }
                ),
                floatfmt=".3f",
            ),
            "",
            "A large positive gap suggests overfitting; a near-zero or negative gap can indicate "
            "a stable fit or underfitting and must be read with the learning curve.",
            "",
            "## Performance by cohort",
            "",
            "Cohort macro-F1 uses all three labels, with zero for a class absent from a small cohort. "
            "Seniority is parsed only from explicit JD level wording. Resume quality is a visible-text "
            "heuristic: missing-info takes precedence when extraction evidence is absent; otherwise "
            "buzzwords or a high contextual-skill omission ratio mark noisy resumes.",
            "",
            "### Job family and split",
            "",
            _markdown_table(
                family_performance.assign(
                    macro_f1=family_performance["macro_f1"].map(lambda value: f"{value:.3f}"),
                    balanced_accuracy=family_performance["balanced_accuracy"].map(
                        lambda value: f"{value:.3f}"
                    ),
                ),
                floatfmt=".3f",
            ),
            "",
            "### Seniority",
            "",
            _markdown_table(
                seniority_performance.assign(
                    macro_f1=seniority_performance["macro_f1"].map(lambda value: f"{value:.3f}"),
                    balanced_accuracy=seniority_performance["balanced_accuracy"].map(
                        lambda value: f"{value:.3f}"
                    ),
                ),
                floatfmt=".3f",
            ),
            "",
            "### Resume quality",
            "",
            _markdown_table(
                quality_performance.assign(
                    macro_f1=quality_performance["macro_f1"].map(lambda value: f"{value:.3f}"),
                    balanced_accuracy=quality_performance["balanced_accuracy"].map(
                        lambda value: f"{value:.3f}"
                    ),
                ),
                floatfmt=".3f",
            ),
            "",
            "### Held-out unseen families",
            "",
            f"Overall unseen-family macro-F1: **{unseen_metrics['macro_f1']:.3f}** "
            f"on {len(unseen)} pairs.",
            "",
            _markdown_table(
                unseen_family_performance.assign(
                    macro_f1=unseen_family_performance["macro_f1"].map(
                        lambda value: f"{value:.3f}"
                    ),
                    balanced_accuracy=unseen_family_performance["balanced_accuracy"].map(
                        lambda value: f"{value:.3f}"
                    ),
                ),
                floatfmt=".3f",
            ),
            "",
            "## 98% accuracy sanity check",
            "",
            f"The selected model's measured regular-test accuracy is **{test_metrics['accuracy']:.3f}**; "
            "this is not a 98% claim.",
            f"- Label shuffle: grouped validation macro-F1 **{np.mean(shuffled_scores):.3f} ± "
            f"{np.std(shuffled_scores, ddof=1):.3f}** after shuffling only the training labels.",
            f"- Split leakage: random KFold macro-F1 **{np.mean(random_scores):.3f} ± "
            f"{np.std(random_scores, ddof=1):.3f}** with {random_exposure:.1%} of validation rows "
            f"sharing a JD with training; GroupKFold macro-F1 **{np.mean(group_scores):.3f} ± "
            f"{np.std(group_scores, ddof=1):.3f}** with {group_exposure:.1%} JD overlap.",
            f"- Trivial majority-class baseline: predicts **{train['label'].mode().iloc[0]}** for every "
            f"test row; macro-F1 **{majority_f1:.3f}**, accuracy **{majority_accuracy:.3f}**.",
            "The synthetic test set therefore supports neither an unqualified 98% accuracy statement "
            "nor random pair-level splitting as an estimate for unseen-JD performance.",
            "",
            "## Fix diagnostics and archived v1 versus v2",
            "",
            "1. Role-family extraction now prefers the destination in explicit transition text "
            "(`from A into B`) instead of the first family mention.",
            "2. The keyword-stuffing feature now treats explicit project-section skill mentions as "
            "context in addition to experience-section mentions.",
            "",
            f"- Transition destination extraction accuracy: "
            f"{fix_checks['transition_before_accuracy']:.1%} before → "
            f"{fix_checks['transition_after_accuracy']:.1%} after on "
            f"{fix_checks['transition_count']} unique held-out transition resumes.",
            f"- Mean contextual-skill omission ratio on {fix_checks['project_resume_count']} held-out "
            f"resumes with skills and projects: {fix_checks['project_stuffing_before']:.3f} before → "
            f"{fix_checks['project_stuffing_after']:.3f} after.",
            "",
        ]
    )
    if fix_impact is not None:
        lines.extend(
            [
                "The archived v1 metrics are from `reports/archive_v1/experiment_log.csv`; "
                "current metrics are from the retrained v2 model. The regular test split changed "
                "with seniority balancing, so these versions are not directly comparable; "
                "the unseen-family hold-out remains family-disjoint.",
                "",
                _markdown_table(
                    fix_impact.assign(
                        before_macro_f1=fix_impact["before_macro_f1"].map(
                            lambda value: f"{value:.3f}"
                        ),
                        after_macro_f1=fix_impact["after_macro_f1"].map(
                            lambda value: f"{value:.3f}"
                        ),
                        delta_macro_f1=fix_impact["delta_macro_f1"].map(
                            lambda value: f"{value:+.3f}"
                        ),
                        before_balanced_accuracy=fix_impact[
                            "before_balanced_accuracy"
                        ].map(lambda value: f"{value:.3f}"),
                        after_balanced_accuracy=fix_impact[
                            "after_balanced_accuracy"
                        ].map(lambda value: f"{value:.3f}"),
                        before_score_mae=fix_impact["before_score_mae"].map(
                            lambda value: f"{value:.2f}"
                        ),
                        after_score_mae=fix_impact["after_score_mae"].map(
                            lambda value: f"{value:.2f}"
                        ),
                    ).rename(
                        columns={
                            "split": "Split",
                            "before_macro_f1": "v1 macro-F1",
                            "after_macro_f1": "v2 macro-F1",
                            "delta_macro_f1": "v2 minus v1 macro-F1",
                            "before_balanced_accuracy": "v1 balanced accuracy",
                            "after_balanced_accuracy": "v2 balanced accuracy",
                            "before_score_mae": "v1 score MAE",
                            "after_score_mae": "v2 score MAE",
                        }
                    ),
                    floatfmt=".3f",
                ),
                "",
            ]
        )
    else:
        lines.extend(
            [
                "No archived v1 experiment log was supplied; rerun with `--baseline-log PATH` to add "
                "the v1/v2 comparison table.",
                "",
            ]
        )
    lines.extend(
        [
            "## Misclassified and hard cases",
            "",
            "The following eight examples are high-confidence errors from the regular test and "
            "unseen-family splits. Root-cause categories are evidence-based triage hypotheses, not "
            "hidden generator scenario labels. Each proposal includes a measurable validation target.",
            "",
        ]
    )
    lines.extend(_render_cases(errors))
    output = report_path / "evaluation.md"
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    LOGGER.info("Evaluation written to %s", output)
    return output


def main() -> None:
    """Expose the complete evaluation report as a module command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument(
        "--baseline-log",
        type=Path,
        help="Archived v1 experiment_log.csv for a v1/v2 hold-out comparison.",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output = run_evaluation(
        data_dir=arguments.data_dir,
        reports_dir=arguments.reports_dir,
        models_dir=arguments.models_dir,
        baseline_log=arguments.baseline_log,
    )
    print(f"Evaluation written to {output}")


if __name__ == "__main__":
    main()
