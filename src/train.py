"""Train and compare grouped resume–job matching models without fold leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import PairFeatureBuilder, load_pair_texts
from src.perturbations import TRAINING_PERTURBATIONS, perturb_record


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Unsuitable", "Partially Suitable", "Suitable")
SCORE_BANDS = {
    "Unsuitable": (0, 44),
    "Partially Suitable": (45, 69),
    "Suitable": (70, 100),
}
SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
SEARCH_ITERATIONS = 6
TRAINING_AUGMENTATION_FRACTION = 0.35
EXPERIMENT_VERSION = "v2"
UNCERTAIN_THRESHOLD = 0.55
_FEATURE_CACHE_LIMIT = 64
_FEATURE_BUILDERS: dict[tuple[str, ...], PairFeatureBuilder] = {}
_BASE_FEATURES: dict[tuple[tuple[str, ...], tuple[str, ...]], pd.DataFrame] = {}
_TRANSFORMED_FEATURES: dict[
    tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], np.ndarray
] = {}


def _clip_score(raw_score: float, label: str) -> int:
    """Keep the displayed integer score inside the model's predicted class band."""
    lower, upper = SCORE_BANDS[label]
    return int(np.clip(np.rint(raw_score), lower, upper))


FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "input_quality": (
        "resume_text_missing",
        "jd_text_missing",
        "resume_skills_missing",
    ),
    "skill_matching": (
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "matched_mandatory_skill_count",
        "missing_mandatory_skill_count",
        "matched_preferred_skill_count",
        "missing_preferred_skill_count",
        "mandatory_skills_not_stated",
        "preferred_skills_not_stated",
        "mandatory_skill_list_empty",
        "preferred_skill_list_empty",
        "skill_jaccard",
        "weighted_skill_overlap",
        "related_skill_coverage",
    ),
    "open_vocab_skills": (
        "open_mandatory_coverage",
        "open_preferred_coverage",
        "open_term_count",
        "open_terms_missing",
        "open_terms_not_stated",
        "open_mandatory_not_stated",
        "open_preferred_not_stated",
    ),
    "text_similarity": ("tfidf_cosine",),
    "experience": (
        "experience_gap",
        "experience_ratio",
        "experience_missing",
        "experience_requirement_missing",
    ),
    "education": (
        "education_match",
        "education_missing",
        "education_requirement_missing",
    ),
    "role_and_title": (
        "role_family_similarity",
        "role_family_missing",
        "title_similarity",
    ),
    "resume_shape": (
        "resume_length_chars",
        "resume_length_words",
        "skill_density",
        "keyword_stuffing_indicator",
        "skills_section_missing",
        "experience_section_missing",
        "skills_section_embedding_missing",
        "requirements_embedding_missing",
    ),
}


class PairFeatureTransformer(BaseEstimator, TransformerMixin):
    """Keep vocabulary and pair features fitted only on the current training fold."""

    def __init__(self, drop_groups: tuple[str, ...] = ()) -> None:
        self.drop_groups = drop_groups

    def fit(self, X: pd.DataFrame, y: object = None) -> PairFeatureTransformer:
        row_ids = _row_ids(X)
        self.builder_key_ = tuple(sorted(row_ids)) if row_ids is not None else None
        if self.builder_key_ is not None and self.builder_key_ in _FEATURE_BUILDERS:
            self.builder_ = _FEATURE_BUILDERS[self.builder_key_]
        else:
            self.builder_ = PairFeatureBuilder(include_embeddings=False).fit(X)
            if self.builder_key_ is not None:
                _cache_put(_FEATURE_BUILDERS, self.builder_key_, self.builder_)
        self.feature_names_in_ = np.asarray(
            [column for column in self.builder_.transform(X.iloc[:0]).columns],
            dtype=object,
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        row_ids = _row_ids(X)
        cache_key = None
        if self.builder_key_ is not None and row_ids is not None:
            cache_key = (self.builder_key_, row_ids, self.drop_groups)
            if cache_key in _TRANSFORMED_FEATURES:
                return _TRANSFORMED_FEATURES[cache_key].copy()
        base_key = (self.builder_key_, row_ids) if self.builder_key_ is not None and row_ids is not None else None
        if base_key is not None and base_key in _BASE_FEATURES:
            features = _BASE_FEATURES[base_key]
        else:
            features = self.builder_.transform(X)
            if base_key is not None:
                _cache_put(_BASE_FEATURES, base_key, features)
        removed = {
            column
            for group in self.drop_groups
            for column in FEATURE_GROUPS[group]
        }
        features = features.drop(columns=[column for column in removed if column in features], errors="ignore")
        expected_columns = self.get_feature_names_out()
        if expected_columns is not None:
            missing_columns = set(expected_columns) - set(features.columns)
            if missing_columns:
                raise ValueError(
                    "Pair features are missing fitted columns: "
                    f"{sorted(missing_columns)}."
                )
            features = features.reindex(columns=expected_columns)
        if features.empty or features.shape[1] == 0:
            raise ValueError("At least one feature must remain after ablation.")
        transformed = features.to_numpy(dtype=float)
        if cache_key is not None:
            _cache_put(_TRANSFORMED_FEATURES, cache_key, transformed)
        return transformed

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        removed = {
            column
            for group in self.drop_groups
            for column in FEATURE_GROUPS[group]
        }
        return np.asarray(
            [name for name in self.feature_names_in_ if name not in removed],
            dtype=object,
        )


def _row_ids(frame: pd.DataFrame) -> tuple[str, ...] | None:
    """Use stable pair IDs to share only transforms fitted on identical fold rows."""
    if "pair_id" not in frame.columns:
        return None
    return tuple(frame["pair_id"].astype(str))


def _cache_put(cache: dict[Any, Any], key: Any, value: Any) -> None:
    """Bound transform reuse so grouped searches remain practical on larger corpora."""
    cache[key] = value
    if len(cache) > _FEATURE_CACHE_LIMIT:
        cache.pop(next(iter(cache)))


def augment_training_rows(
    frame: pd.DataFrame,
    labels: Sequence[str],
    *,
    fraction: float = TRAINING_AUGMENTATION_FRACTION,
    seed: int = SEED,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Create reproducible copies for fit rows without mutating clean evaluation data."""
    if not 0 <= fraction <= 1:
        raise ValueError("Augmentation fraction must be between zero and one.")
    if len(frame) != len(labels):
        raise ValueError("Training rows and labels must have equal lengths.")
    if "pair_id" not in frame.columns:
        raise ValueError("Augmentation requires stable pair_id values.")
    pair_ids = frame["pair_id"].astype(str).tolist()
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Augmentation requires unique clean pair_id values.")
    clean = frame.copy().reset_index(drop=True)
    clean["is_augmented"] = False
    target_values = np.asarray(labels)
    if frame.empty or fraction == 0:
        return clean, target_values.copy()

    copy_count = max(1, int(round(len(frame) * fraction)))
    ranked_indices = sorted(
        range(len(pair_ids)),
        key=lambda index: hashlib.sha256(
            f"{seed}:{pair_ids[index]}".encode("utf-8")
        ).digest(),
    )
    selected_indices = ranked_indices[:copy_count]
    original_ids = set(pair_ids)
    augmented_rows = []
    for index in selected_indices:
        pair_id = pair_ids[index]
        augmented_id = f"{pair_id}_aug"
        if augmented_id in original_ids:
            raise ValueError(f"Augmented pair_id would collide with clean row: {augmented_id}")
        record = clean.iloc[index].to_dict()
        augmented = perturb_record(
            record,
            seed=int.from_bytes(
                hashlib.sha256(f"{seed}:{pair_id}:text".encode("utf-8")).digest()[:8],
                "big",
            ),
            operations=TRAINING_PERTURBATIONS,
        )
        augmented["pair_id"] = augmented_id
        augmented["label"] = target_values[index]
        augmented["is_augmented"] = True
        augmented_rows.append(augmented)

    augmented_frame = pd.concat(
        [clean, pd.DataFrame.from_records(augmented_rows)],
        ignore_index=True,
    )
    augmented_labels = np.concatenate(
        [target_values, target_values[selected_indices]],
    )
    if augmented_frame["pair_id"].duplicated().any():
        raise ValueError("Augmentation created duplicate pair_id values.")
    return augmented_frame, augmented_labels


class AugmentingPipeline(Pipeline):
    """Augment only the rows passed to a model's fit call."""

    def __init__(
        self,
        steps: Sequence[tuple[str, Any]],
        *,
        transform_input: Sequence[str] | None = None,
        memory: Any = None,
        verbose: bool = False,
        augmentation_fraction: float = TRAINING_AUGMENTATION_FRACTION,
        augmentation_seed: int = SEED,
    ) -> None:
        self.augmentation_fraction = augmentation_fraction
        self.augmentation_seed = augmentation_seed
        super().__init__(
            steps,
            transform_input=transform_input,
            memory=memory,
            verbose=verbose,
        )

    def fit(self, X: pd.DataFrame, y: object = None, **params: Any) -> AugmentingPipeline:
        """Augment only the current fit partition, leaving calibration and validation clean."""
        fit_rows = X
        fit_labels = y
        if y is not None and self.augmentation_fraction:
            fit_rows, fit_labels = augment_training_rows(
                X,
                y,
                fraction=self.augmentation_fraction,
                seed=self.augmentation_seed,
            )
        super().fit(fit_rows, fit_labels, **params)
        return self


class MulticlassPlattCalibrator:
    """Calibrate each class against a held-out, job-grouped calibration subset."""

    def fit(self, probabilities: np.ndarray, labels: Sequence[str]) -> MulticlassPlattCalibrator:
        from sklearn.linear_model import LogisticRegression

        matrix = _validate_probability_matrix(probabilities)
        targets = np.asarray(labels)
        self.models_ = []
        for label in LABELS:
            binary_target = (targets == label).astype(int)
            if np.unique(binary_target).size != 2:
                raise ValueError(
                    f"Calibration data must contain positive and negative examples for {label}."
                )
            model = LogisticRegression(solver="lbfgs", max_iter=500, random_state=SEED)
            model.fit(_logit(matrix[:, LABELS.index(label)]).reshape(-1, 1), binary_target)
            self.models_.append(model)
        return self

    def predict_proba(self, probabilities: np.ndarray) -> np.ndarray:
        matrix = _validate_probability_matrix(probabilities)
        calibrated = np.column_stack(
            [
                model.predict_proba(_logit(matrix[:, index]).reshape(-1, 1))[:, 1]
                for index, model in enumerate(self.models_)
            ]
        )
        calibrated = np.clip(calibrated, 1e-12, 1.0)
        return calibrated / calibrated.sum(axis=1, keepdims=True)


@dataclass
class SavedMatcher:
    """Bundle the fitted feature pipeline with calibration and score mapping."""

    estimator: Pipeline
    calibrator: MulticlassPlattCalibrator
    class_score_means: np.ndarray
    model_name: str
    uncertain_threshold: float = UNCERTAIN_THRESHOLD

    def predict(self, resume: str | None, job_description: str | None) -> dict[str, Any]:
        """Return JSON-friendly predictions and explicitly mark weak confidence."""
        pairs = pd.DataFrame(
            [
                {
                    "resume_text": resume or "",
                    "jd_text": job_description or "",
                }
            ]
        )
        probabilities = self.calibrator.predict_proba(
            _aligned_probabilities(self.estimator, pairs)
        )
        row = probabilities[0]
        confidence = float(np.max(row))
        label = LABELS[int(np.argmax(row))]
        raw_score = float(np.dot(row, self.class_score_means))
        return {
            "label": label,
            "score": _clip_score(raw_score, label),
            "raw_score": raw_score,
            "probabilities": {
                label: float(row[index]) for index, label in enumerate(LABELS)
            },
            "uncertain": confidence < self.uncertain_threshold,
        }


def _validate_probability_matrix(probabilities: np.ndarray) -> np.ndarray:
    """Reject malformed class scores before calibration or normalization."""
    matrix = np.asarray(probabilities, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(LABELS):
        raise ValueError(f"Expected probability matrix with {len(LABELS)} columns.")
    if not np.isfinite(matrix).all():
        raise ValueError("Probability matrix contains non-finite values.")
    return np.clip(matrix, 1e-8, 1.0)


def _logit(values: np.ndarray) -> np.ndarray:
    """Convert class probabilities to stable Platt-scaling inputs."""
    clipped = np.clip(values, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _model_specs() -> dict[str, tuple[object, dict[str, list[Any]], bool]]:
    """Define a small, reproducible search space for each required classifier."""
    return {
        "Logistic Regression": (
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            ),
            {"classifier__C": [0.1, 1.0, 10.0]},
            True,
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced",
                n_estimators=120,
                n_jobs=1,
                random_state=SEED,
            ),
            {
                "classifier__max_depth": [None, 16, 28],
                "classifier__min_samples_leaf": [1, 3, 6],
            },
            False,
        ),
        "LightGBM": (
            _lightgbm_classifier(),
            {
                "classifier__n_estimators": [80, 140, 200],
                "classifier__num_leaves": [15, 31],
                "classifier__learning_rate": [0.05, 0.1],
            },
            False,
        ),
    }


def _lightgbm_classifier() -> object:
    """Import LightGBM only when model comparison is requested."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise RuntimeError(
            "LightGBM is required for the requested model comparison; install requirements.txt."
        ) from error
    return LGBMClassifier(
        class_weight="balanced",
        n_jobs=1,
        random_state=SEED,
        verbosity=-1,
    )


def _pipeline(
    classifier: object,
    *,
    scale: bool,
    drop_groups: tuple[str, ...] = (),
) -> AugmentingPipeline:
    """Put fold-fitted features, imputation, scaling, and classification together."""
    return AugmentingPipeline(
        steps=[
            ("features", PairFeatureTransformer(drop_groups=drop_groups)),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler() if scale else "passthrough"),
            ("classifier", classifier),
        ]
    )


def _search_model(
    model_name: str,
    train: pd.DataFrame,
    *,
    drop_groups: tuple[str, ...] = (),
) -> RandomizedSearchCV:
    """Tune model parameters with grouped inner CV and fold-local preprocessing."""
    classifier, distributions, scale = _model_specs()[model_name]
    search = RandomizedSearchCV(
        estimator=_pipeline(classifier, scale=scale, drop_groups=drop_groups),
        param_distributions=distributions,
        n_iter=SEARCH_ITERATIONS,
        scoring="f1_macro",
        cv=GroupKFold(n_splits=INNER_FOLDS),
        n_jobs=1,
        random_state=SEED,
        refit=True,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(train, train["label"], groups=train["jd_id"])
    return search


def _make_outer_splits(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create five disjoint JD folds from the designated development split."""
    splitter = GroupKFold(n_splits=OUTER_FOLDS)
    splits = list(splitter.split(frame, frame["label"], groups=frame["jd_id"]))
    for training, validation in splits:
        overlap = set(frame.iloc[training]["jd_id"]) & set(frame.iloc[validation]["jd_id"])
        if overlap:
            raise ValueError(f"GroupKFold leaked job descriptions: {sorted(overlap)}")
    return splits


def _calibration_partition(
    frame: pd.DataFrame,
    *,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve whole job-description groups for calibration within development data."""
    splitter = GroupShuffleSplit(n_splits=20, test_size=0.2, random_state=seed)
    for training, calibration in splitter.split(frame, groups=frame["jd_id"]):
        model_frame = frame.iloc[training].copy()
        calibration_frame = frame.iloc[calibration].copy()
        if set(model_frame["label"]) == set(LABELS) and set(calibration_frame["label"]) == set(LABELS):
            return model_frame, calibration_frame
    raise ValueError("Could not reserve group-disjoint calibration data containing all three classes.")


def _aligned_probabilities(estimator: Pipeline, pairs: pd.DataFrame) -> np.ndarray:
    """Return model probabilities in the fixed human-readable class order."""
    raw = estimator.predict_proba(pairs)
    classes = estimator.classes_
    aligned = np.zeros((len(pairs), len(LABELS)), dtype=float)
    for source_index, label in enumerate(classes):
        aligned[:, LABELS.index(str(label))] = raw[:, source_index]
    return _validate_probability_matrix(aligned)


def _threshold_predictions(
    similarities: np.ndarray,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Map TF–IDF cosine values to the three ordered suitability classes."""
    return np.where(similarities < lower, 0, np.where(similarities >= upper, 2, 1))


def _tune_baseline_thresholds(
    similarities: np.ndarray,
    labels: Sequence[str],
) -> tuple[float, float]:
    """Choose two similarity cutoffs by macro-F1 on training-fold examples only."""
    values = np.asarray(similarities, dtype=float)
    target = np.asarray([LABELS.index(label) for label in labels])
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Cannot tune the TF-IDF baseline without observed similarities.")
    candidates = np.unique(np.quantile(finite, np.linspace(0.05, 0.95, 19)))
    best: tuple[float, float, float] | None = None
    for lower, upper in product(candidates, repeat=2):
        if lower >= upper:
            continue
        predictions = _threshold_predictions(np.nan_to_num(values, nan=float(np.median(finite))), lower, upper)
        score = f1_score(target, predictions, average="macro", labels=np.arange(3), zero_division=0)
        if best is None or score > best[0]:
            best = (float(score), float(lower), float(upper))
    if best is None:
        midpoint = float(np.median(finite))
        return midpoint, midpoint + max(1e-6, abs(midpoint) * 1e-6)
    return best[1], best[2]


def _baseline_probabilities(
    similarities: np.ndarray,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Create a smooth ordered probability distribution around tuned cutoffs."""
    values = np.nan_to_num(similarities, nan=(lower + upper) / 2)
    temperature = max((upper - lower) / 4, 0.015)
    unsuitable = 1 / (1 + np.exp(np.clip((values - lower) / temperature, -40, 40)))
    suitable = 1 / (1 + np.exp(np.clip((upper - values) / temperature, -40, 40)))
    partial = np.maximum(1 - unsuitable - suitable, 1e-8)
    probabilities = np.column_stack((unsuitable, partial, suitable))
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _class_score_means(frame: pd.DataFrame) -> np.ndarray:
    """Map calibrated class probabilities to score expectations using training labels."""
    means = frame.groupby("label")["score"].mean()
    absent = set(LABELS) - set(means.index)
    if absent:
        raise ValueError(f"Training labels missing classes required for score mapping: {sorted(absent)}")
    return means.reindex(LABELS).to_numpy(dtype=float)


def _expected_score(probabilities: np.ndarray, class_scores: np.ndarray) -> np.ndarray:
    """Derive a 0–100 estimate as the expectation over calibrated class probabilities."""
    return np.asarray(probabilities) @ class_scores


def _calibration_error(probabilities: np.ndarray, labels: Sequence[str]) -> float:
    """Measure top-label expected calibration error in ten equal-width bins."""
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    actual = np.asarray([LABELS.index(label) for label in labels])
    error = 0.0
    edges = np.linspace(0, 1, 11)
    for index in range(len(edges) - 1):
        selected = (confidence >= edges[index]) & (
            confidence <= edges[index + 1] if index == len(edges) - 2 else confidence < edges[index + 1]
        )
        if selected.any():
            error += selected.mean() * abs(
                float((predicted[selected] == actual[selected]).mean())
                - float(confidence[selected].mean())
            )
    return float(error)


def _metric_values(
    labels: Sequence[str],
    probabilities: np.ndarray,
    scores: Sequence[float],
    class_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute classifier, ranking, score, and calibration metrics together."""
    target = np.asarray(labels)
    predicted_indices = probabilities.argmax(axis=1)
    predicted_labels = np.asarray(LABELS)[predicted_indices]
    predicted_score = _expected_score(probabilities, class_scores)
    try:
        correlation = float(spearmanr(np.asarray(scores, dtype=float), predicted_score).statistic)
    except (ValueError, FloatingPointError):
        correlation = float("nan")
    per_class = f1_score(target, predicted_labels, labels=LABELS, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(target, predicted_labels, labels=LABELS, average="macro", zero_division=0)),
        "f1_unsuitable": float(per_class[0]),
        "f1_partially_suitable": float(per_class[1]),
        "f1_suitable": float(per_class[2]),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted_labels)),
        "score_mae": float(mean_absolute_error(scores, predicted_score)),
        "score_spearman": correlation,
        "calibration_error": _calibration_error(probabilities, target),
        "brier_score": float(
            np.mean(
                np.sum(
                    (probabilities - np.eye(len(LABELS))[[LABELS.index(label) for label in target]]) ** 2,
                    axis=1,
                )
            )
        ),
        "uncertain_rate": float((probabilities.max(axis=1) < UNCERTAIN_THRESHOLD).mean()),
    }


def _metric_row(
    *,
    model: str,
    feature_set: str,
    params: dict[str, Any],
    split: str,
    fold: int | str,
    train_labels: Sequence[str],
    train_scores: Sequence[float],
    train_probabilities: np.ndarray,
    validation: pd.DataFrame,
    validation_probabilities: np.ndarray,
    class_scores: np.ndarray,
) -> dict[str, Any]:
    """Produce a fully reproducible CSV record for one fit/evaluation run."""
    train_metrics = _metric_values(
        train_labels,
        train_probabilities,
        train_scores,
        class_scores,
    )
    validation_metrics = _metric_values(
        validation["label"],
        validation_probabilities,
        validation["score"],
        class_scores,
    )
    return {
        "version": EXPERIMENT_VERSION,
        "model": model,
        "feature_set": feature_set,
        "params": json.dumps(params, sort_keys=True, default=str),
        "split": split,
        "fold": fold,
        "n_train": len(train_labels),
        "n_validation": len(validation),
        **validation_metrics,
        "train_macro_f1": train_metrics["macro_f1"],
        "train_val_gap": train_metrics["macro_f1"] - validation_metrics["macro_f1"],
    }

def _append_metric(
    records: list[dict[str, Any]],
    *,
    model: str,
    feature_set: str,
    params: dict[str, Any],
    split: str,
    fold: int | str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    train_probabilities: np.ndarray,
    validation_probabilities: np.ndarray,
) -> None:
    """Keep experiment rows consistent across folds, ablations, and holdouts."""
    class_scores = _class_score_means(train)
    row = _metric_row(
        model=model,
        feature_set=feature_set,
        params=params,
        split=split,
        fold=fold,
        train_labels=train["label"],
        train_scores=train["score"],
        train_probabilities=train_probabilities,
        validation=validation,
        validation_probabilities=validation_probabilities,
        class_scores=class_scores,
    )
    records.append(row)


def _prepare_baseline_features(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the baseline vectorizer on fit rows, then transform calibration and validation."""
    builder = PairFeatureBuilder(include_embeddings=False).fit(train)
    training = builder.transform(train)["tfidf_cosine"].to_numpy(dtype=float)
    calibration_values = builder.transform(calibration)["tfidf_cosine"].to_numpy(dtype=float)
    validation_values = builder.transform(validation)["tfidf_cosine"].to_numpy(dtype=float)
    return training, calibration_values, validation_values


def _evaluate_baseline_fold(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Tune and calibrate the cosine-only baseline without seeing held-out jobs."""
    training_similarity, calibration_similarity, validation_similarity = _prepare_baseline_features(
        train,
        calibration,
        validation,
    )
    thresholds = _tune_baseline_thresholds(training_similarity, train["label"])
    training_probabilities = _baseline_probabilities(training_similarity, *thresholds)
    calibration_probabilities = _baseline_probabilities(calibration_similarity, *thresholds)
    validation_probabilities = _baseline_probabilities(validation_similarity, *thresholds)
    calibrator = MulticlassPlattCalibrator().fit(calibration_probabilities, calibration["label"])
    return (
        calibrator.predict_proba(training_probabilities),
        calibrator.predict_proba(validation_probabilities),
        validation_probabilities,
        {"lower_threshold": thresholds[0], "upper_threshold": thresholds[1]},
    )


def _evaluate_model_fold(
    model_name: str,
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[RandomizedSearchCV, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Tune, calibrate, and evaluate a classifier using group-disjoint jobs."""
    search = _search_model(model_name, train)
    estimator = search.best_estimator_
    calibration_raw = _aligned_probabilities(estimator, calibration)
    validation_raw = _aligned_probabilities(estimator, validation)
    train_raw = _aligned_probabilities(estimator, train)
    calibrator = MulticlassPlattCalibrator().fit(calibration_raw, calibration["label"])
    params = {
        **search.best_params_,
        "inner_cv_macro_f1": float(search.best_score_),
        "augmentation_fraction": TRAINING_AUGMENTATION_FRACTION,
        "augmentation_operations": TRAINING_PERTURBATIONS,
    }
    return (
        search,
        calibrator.predict_proba(train_raw),
        calibrator.predict_proba(validation_raw),
        validation_raw,
        params,
    )


def _save_experiment_log(path: Path, records: list[dict[str, Any]]) -> None:
    """Persist every fold and final holdout result as a flat, appendable CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(records).to_csv(path, index=False)


def _prepare_artifact_classes() -> None:
    """Make command-line-defined classes reloadable from the importable package."""
    if __name__ == "__main__":
        sys.modules["src.train"] = sys.modules[__name__]
    for model_class in (
        PairFeatureTransformer,
        AugmentingPipeline,
        MulticlassPlattCalibrator,
        SavedMatcher,
    ):
        model_class.__module__ = "src.train"


def _write_comparison(
    path: Path,
    records: list[dict[str, Any]],
    *,
    selected_model: str,
    ablation_summary: pd.DataFrame,
    best_params: dict[str, Any],
) -> None:
    """Generate evidence-based model selection notes directly from logged metrics."""
    frame = pd.DataFrame.from_records(records)
    cv = frame.loc[(frame["split"] == "group_cv") & (frame["feature_set"] == "all_features")]
    means = cv.groupby("model").agg(
        macro_f1=("macro_f1", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        score_mae=("score_mae", "mean"),
        score_spearman=("score_spearman", "mean"),
        brier_score=("brier_score", "mean"),
        calibration_error=("calibration_error", "mean"),
        train_val_gap=("train_val_gap", "mean"),
    ).sort_values("macro_f1", ascending=False)
    holdouts = frame.loc[frame["split"].isin(["test", "test_unseen_family"])]
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model comparison",
        "",
        f"Experiment version **{EXPERIMENT_VERSION}**, generated by `python -m src.train` "
        "from the persisted synthetic dataset. "
        "Model selection uses only five-fold GroupKFold validation over training job descriptions; "
        "the regular test split and unseen-family hold-out are not used to select models.",
        "",
        "## Protocol",
        "",
        "- Each validation fold holds out complete `jd_id` groups. Inner three-fold grouped "
        "RandomizedSearchCV selects model parameters.",
        "- TF-IDF, numeric imputation, and Logistic Regression scaling are fit inside each inner "
        "fold; embeddings are excluded to keep this training run offline and reproducible.",
        "- The calibration subset is a separate 20% group split of each outer training fold. "
        "One-vs-rest Platt scaling is fitted there; the uncertain flag is set when maximum "
        f"calibrated probability is below {UNCERTAIN_THRESHOLD:.2f}.",
        f"- Each model fit augments a deterministic {TRAINING_AUGMENTATION_FRACTION:.0%} of its "
        "fit rows only; calibration, validation, and hold-out rows remain clean.",
        "- The score regressor is not fitted separately: predicted score is the expectation of "
        "calibrated class probabilities against training-fold mean scores for each class.",
        "- The baseline uses TF-IDF cosine only. Two thresholds are selected by training-fold "
        "macro-F1, then its probability outputs are Platt-calibrated.",
        "",
        "## Grouped cross-validation results",
        "",
        _markdown_table(means.reset_index(), floatfmt=".3f"),
        "",
        f"Selected model: **{selected_model}**, based on mean grouped-validation macro-F1. "
        "Final parameters: `" + json.dumps(best_params, sort_keys=True, default=str) + "`.",
        "",
        "## Hold-out results",
        "",
        _markdown_table(holdouts.loc[holdouts["model"] == selected_model, [
            "split", "macro_f1", "balanced_accuracy", "score_mae", "score_spearman",
            "calibration_error", "brier_score", "uncertain_rate",
        ]], floatfmt=".3f"),
        "",
        "The `test` split contains unseen job descriptions from represented families; "
        "`test_unseen_family` contains entire design and operations families excluded from training. "
        "All reported scores are measurements on these synthetic labels only.",
        "",
        "## Ablation study",
        "",
        "Each row removes one feature group from the selected model while keeping its outer-fold "
        "parameters fixed. Positive delta means the full feature set performed better.",
        "",
        _markdown_table(ablation_summary, floatfmt=".3f"),
        "",
        "## Selection rationale and limitations",
        "",
        f"The final artifact is the selected **{selected_model}** model because it achieved the "
        "highest mean grouped-validation macro-F1 among the compared candidates. Review its "
        "per-class F1, score errors, calibration, train–validation gap, hold-out rows, and ablations "
        "in `reports/experiment_log.csv` before interpreting that selection.",
        "This synthetic corpus does not establish real hiring validity or fairness. "
        "The generated family and text patterns are simpler than real recruitment data.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _markdown_table(frame: pd.DataFrame, *, floatfmt: str) -> str:
    """Render compact Markdown tables without requiring an undeclared package."""
    formatted = frame.copy()
    for column in formatted.select_dtypes(include="number"):
        formatted[column] = formatted[column].map(
            lambda value: format(value, floatfmt) if pd.notna(value) else "n/a"
        )
    headers = [str(column) for column in formatted.columns]
    rows = [[str(value) for value in row] for row in formatted.itertuples(index=False, name=None)]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    render = lambda row: "| " + " | ".join(
        value.ljust(widths[index]) for index, value in enumerate(row)
    ) + " |"
    return "\n".join(
        [render(headers), "| " + " | ".join("-" * width for width in widths) + " |"]
        + [render(row) for row in rows]
    )


def run_training(
    *,
    data_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> Path:
    """Run grouped model selection, ablations, hold-outs, and save the best artifact."""
    root = PROJECT_ROOT
    data_path = Path(data_dir) if data_dir is not None else root / "data"
    report_path = Path(reports_dir) if reports_dir is not None else root / "reports"
    model_path = Path(models_dir) if models_dir is not None else root / "models"
    pairs = pd.read_csv(data_path / "pairs.csv")
    required = {"pair_id", "jd_id", "resume_id", "label", "score", "split", "job_family"}
    missing = required - set(pairs.columns)
    if missing:
        raise ValueError(f"pairs.csv is missing required columns: {sorted(missing)}")
    if set(pairs["label"].dropna()) != set(LABELS):
        raise ValueError("Training requires all three documented suitability labels.")
    pairs = load_pair_texts(pairs, data_path)
    train = pairs.loc[pairs["split"] == "train"].reset_index(drop=True)
    test = pairs.loc[pairs["split"] == "test"].reset_index(drop=True)
    unseen = pairs.loc[pairs["split"] == "test_unseen_family"].reset_index(drop=True)
    if train.empty or test.empty or unseen.empty:
        raise ValueError("Expected non-empty train, test, and test_unseen_family splits.")
    if set(train["jd_id"]) & (set(test["jd_id"]) | set(unseen["jd_id"])):
        raise ValueError("A job description occurs in both training and a hold-out split.")
    if set(train["job_family"]) & set(unseen["job_family"]):
        raise ValueError("Unseen-family hold-out contains a family represented in training.")

    specs = _model_specs()
    model_names = tuple(specs)
    outer_splits = _make_outer_splits(train)
    class_scores = _class_score_means(train)
    records: list[dict[str, Any]] = []
    oof_raw = {
        name: np.full((len(train), len(LABELS)), np.nan, dtype=float)
        for name in ("TF-IDF cosine", *model_names)
    }
    fold_params: dict[str, dict[int, dict[str, Any]]] = {
        name: {} for name in model_names
    }

    for fold_number, (outer_train_indices, validation_indices) in enumerate(outer_splits, start=1):
        LOGGER.info("Evaluating grouped fold %d/%d", fold_number, len(outer_splits))
        outer_train = train.iloc[outer_train_indices].copy()
        validation = train.iloc[validation_indices].copy()
        model_train, calibration = _calibration_partition(outer_train, seed=SEED + fold_number)

        baseline_train_probs, baseline_validation_probs, baseline_raw, baseline_params = (
            _evaluate_baseline_fold(model_train, calibration, validation)
        )
        oof_raw["TF-IDF cosine"][validation_indices] = baseline_raw
        _append_metric(
            records,
            model="TF-IDF cosine",
            feature_set="all_features",
            params=baseline_params,
            split="group_cv",
            fold=fold_number,
            train=model_train,
            validation=validation,
            train_probabilities=baseline_train_probs,
            validation_probabilities=baseline_validation_probs,
        )

        for model_name in model_names:
            LOGGER.info("Tuning %s in grouped fold %d", model_name, fold_number)
            search, train_probabilities, validation_probabilities, validation_raw, params = (
                _evaluate_model_fold(model_name, model_train, calibration, validation)
            )
            fold_params[model_name][fold_number] = params
            oof_raw[model_name][validation_indices] = validation_raw
            _append_metric(
                records,
                model=model_name,
                feature_set="all_features",
                params=params,
                split="group_cv",
                fold=fold_number,
                train=model_train,
                validation=validation,
                train_probabilities=train_probabilities,
                validation_probabilities=validation_probabilities,
            )

    cv_scores = (
        pd.DataFrame.from_records(records)
        .loc[lambda data: (data["split"] == "group_cv") & (data["feature_set"] == "all_features")]
        .groupby("model")["macro_f1"]
        .mean()
        .sort_values(ascending=False)
    )
    selected_model = str(cv_scores.index[0])
    LOGGER.info("Selected %s from grouped validation; running feature ablations", selected_model)

    ablation_rows: list[dict[str, Any]] = []
    selected_classifier = _model_specs()[selected_model][0]
    selected_scale = _model_specs()[selected_model][2]
    for fold_number, (outer_train_indices, validation_indices) in enumerate(outer_splits, start=1):
        outer_train = train.iloc[outer_train_indices].copy()
        validation = train.iloc[validation_indices].copy()
        model_train, calibration = _calibration_partition(outer_train, seed=SEED + fold_number)
        params = fold_params[selected_model][fold_number]
        tuned_params = {key: value for key, value in params.items() if key.startswith("classifier__")}
        for removed_group in FEATURE_GROUPS:
            model = _pipeline(
                selected_classifier,
                scale=selected_scale,
                drop_groups=(removed_group,),
            )
            model.set_params(**tuned_params)
            model.fit(model_train, model_train["label"])
            calibration_raw = _aligned_probabilities(model, calibration)
            validation_raw = _aligned_probabilities(model, validation)
            train_raw = _aligned_probabilities(model, model_train)
            calibrator = MulticlassPlattCalibrator().fit(calibration_raw, calibration["label"])
            _append_metric(
                records,
                model=selected_model,
                feature_set=f"without_{removed_group}",
                params={**tuned_params, "ablation": removed_group},
                split="ablation",
                fold=fold_number,
                train=model_train,
                validation=validation,
                train_probabilities=calibrator.predict_proba(train_raw),
                validation_probabilities=calibrator.predict_proba(validation_raw),
            )
            ablation_rows.append(
                {
                    "removed_feature_group": removed_group,
                    "fold": fold_number,
                    "macro_f1": f1_score(
                        validation["label"],
                        np.asarray(LABELS)[calibrator.predict_proba(validation_raw).argmax(axis=1)],
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    ),
                }
            )

    ablation_summary = pd.DataFrame(ablation_rows).groupby("removed_feature_group", as_index=False)[
        "macro_f1"
    ].mean()
    full_cv_mean = float(cv_scores[selected_model])
    ablation_summary["delta_full_minus_ablated"] = full_cv_mean - ablation_summary["macro_f1"]
    ablation_summary = ablation_summary.sort_values("delta_full_minus_ablated", ascending=False)

    baseline_final_builder = PairFeatureBuilder(include_embeddings=False).fit(train)
    train_similarity = baseline_final_builder.transform(train)["tfidf_cosine"].to_numpy(dtype=float)
    baseline_thresholds = _tune_baseline_thresholds(train_similarity, train["label"])
    baseline_train_raw = _baseline_probabilities(train_similarity, *baseline_thresholds)
    baseline_calibrator = MulticlassPlattCalibrator().fit(
        oof_raw["TF-IDF cosine"],
        train["label"],
    )
    baseline_train_probabilities = baseline_calibrator.predict_proba(baseline_train_raw)
    for split_name, holdout in (("test", test), ("test_unseen_family", unseen)):
        holdout_similarity = baseline_final_builder.transform(holdout)["tfidf_cosine"].to_numpy(dtype=float)
        holdout_probabilities = baseline_calibrator.predict_proba(
            _baseline_probabilities(holdout_similarity, *baseline_thresholds)
        )
        _append_metric(
            records,
            model="TF-IDF cosine",
            feature_set="all_features",
            params={"lower_threshold": baseline_thresholds[0], "upper_threshold": baseline_thresholds[1]},
            split=split_name,
            fold="final",
            train=train,
            validation=holdout,
            train_probabilities=baseline_train_probabilities,
            validation_probabilities=holdout_probabilities,
        )

    final_models: dict[str, tuple[Pipeline, MulticlassPlattCalibrator, dict[str, Any]]] = {}
    for model_name in model_names:
        LOGGER.info("Fitting final %s model", model_name)
        final_search = _search_model(model_name, train)
        estimator = final_search.best_estimator_
        calibrator = MulticlassPlattCalibrator().fit(oof_raw[model_name], train["label"])
        final_models[model_name] = (
            estimator,
            calibrator,
            {
                **final_search.best_params_,
                "inner_cv_macro_f1": float(final_search.best_score_),
                "augmentation_fraction": TRAINING_AUGMENTATION_FRACTION,
                "augmentation_operations": TRAINING_PERTURBATIONS,
            },
        )
        train_probabilities = calibrator.predict_proba(_aligned_probabilities(estimator, train))
        for split_name, holdout in (("test", test), ("test_unseen_family", unseen)):
            holdout_probabilities = calibrator.predict_proba(_aligned_probabilities(estimator, holdout))
            _append_metric(
                records,
                model=model_name,
                feature_set="all_features",
                params=final_models[model_name][2],
                split=split_name,
                fold="final",
                train=train,
                validation=holdout,
                train_probabilities=train_probabilities,
                validation_probabilities=holdout_probabilities,
            )

    selected_estimator, selected_calibrator, selected_params = final_models[selected_model]
    matcher = SavedMatcher(
        estimator=selected_estimator,
        calibrator=selected_calibrator,
        class_score_means=class_scores,
        model_name=selected_model,
    )
    model_path.mkdir(parents=True, exist_ok=True)
    artifact_path = model_path / "best_model.joblib"
    _prepare_artifact_classes()
    joblib.dump(matcher, artifact_path)

    log_path = report_path / "experiment_log.csv"
    _save_experiment_log(log_path, records)
    _write_comparison(
        report_path / "model_comparison.md",
        records,
        selected_model=selected_model,
        ablation_summary=ablation_summary,
        best_params=selected_params,
    )
    LOGGER.info("Saved selected %s model to %s", selected_model, artifact_path)
    return artifact_path


def main() -> None:
    """Expose the complete reproducible training run as a module command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    artifact = run_training(
        data_dir=arguments.data_dir,
        reports_dir=arguments.reports_dir,
        models_dir=arguments.models_dir,
    )
    print(f"Best model saved to {artifact}")


if __name__ == "__main__":
    main()
