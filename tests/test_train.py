import json

import numpy as np
import pandas as pd

from src.train import (
    FEATURE_GROUPS,
    LABELS,
    MulticlassPlattCalibrator,
    PairFeatureTransformer,
    SavedMatcher,
    _prepare_artifact_classes,
    _make_outer_splits,
)


class _StaticEstimator:
    classes_ = np.asarray(LABELS)

    def predict_proba(self, pairs):
        assert pairs.loc[0, "resume_text"] == ""
        assert pairs.loc[0, "jd_text"] == "garbage input"
        return np.asarray([[0.2, 0.3, 0.5]])


class _IdentityCalibrator:
    def predict_proba(self, probabilities):
        return probabilities


def test_pair_feature_transformer_fits_tfidf_on_training_rows_only():
    training = pd.DataFrame(
        {
            "resume_text": ["Python backend engineer builds reliable services"],
            "jd_text": ["Python backend role building APIs"],
            "job_family": ["software development"],
            "split": ["train"],
        }
    )
    validation = pd.DataFrame(
        {
            "resume_text": ["Unseenframework specialist"],
            "jd_text": ["Unseenframework role"],
            "job_family": ["software development"],
            "split": ["test"],
        }
    )

    transformer = PairFeatureTransformer().fit(training)
    transformed = transformer.transform(validation)

    assert "unseenframework" not in transformer.builder_._vectorizer.vocabulary_
    assert transformed.shape[0] == 1
    assert transformed.shape[1] > 0


def test_open_vocabulary_features_have_a_dedicated_ablation_group():
    training = pd.DataFrame(
        {
            "resume_text": ["Built dashboards in Looker Studio."],
            "jd_text": ["Requirements: Looker Studio experience."],
            "split": ["train"],
        }
    )
    complete = PairFeatureTransformer().fit(training)
    ablated = PairFeatureTransformer(drop_groups=("open_vocab_skills",)).fit(training)

    assert {
        "open_mandatory_coverage",
        "open_preferred_coverage",
        "open_term_count",
        "open_terms_missing",
    }.issubset(FEATURE_GROUPS["open_vocab_skills"])
    assert ablated.transform(training).shape[1] < complete.transform(training).shape[1]


def test_outer_group_folds_never_split_a_job_description():
    frame = pd.DataFrame(
        [
            {"jd_id": f"jd_{group}", "label": LABELS[index % len(LABELS)]}
            for group in range(10)
            for index in range(3)
        ]
    )

    folds = _make_outer_splits(frame)

    assert len(folds) == 5
    for training, validation in folds:
        assert set(frame.iloc[training]["jd_id"]).isdisjoint(frame.iloc[validation]["jd_id"])


def test_platt_calibration_returns_normalized_class_probabilities():
    labels = [label for label in LABELS for _ in range(8)]
    probabilities = np.tile([0.6, 0.3, 0.1], (len(labels), 1))
    for index, label in enumerate(LABELS):
        probabilities[index * 8 : (index + 1) * 8, index] = 0.8
        probabilities[index * 8 : (index + 1) * 8] /= probabilities[
            index * 8 : (index + 1) * 8
        ].sum(axis=1, keepdims=True)

    calibrated = MulticlassPlattCalibrator().fit(probabilities, labels).predict_proba(probabilities)

    assert calibrated.shape == (len(labels), len(LABELS))
    assert np.allclose(calibrated.sum(axis=1), 1.0)
    assert np.isfinite(calibrated).all()


def test_artifact_classes_use_importable_module_path():
    _prepare_artifact_classes()

    assert PairFeatureTransformer.__module__ == "src.train"
    assert MulticlassPlattCalibrator.__module__ == "src.train"
    assert SavedMatcher.__module__ == "src.train"


def test_saved_matcher_returns_json_serializable_single_prediction():
    matcher = SavedMatcher(
        estimator=_StaticEstimator(),
        calibrator=_IdentityCalibrator(),
        class_score_means=np.asarray([20.0, 55.0, 85.0]),
        model_name="test",
    )

    result = matcher.predict(None, "garbage input")

    assert result["label"] == "Suitable"
    assert result["score"] == 70
    assert result["raw_score"] == 63.0
    assert result["uncertain"] is True
    assert json.loads(json.dumps(result)) == result
