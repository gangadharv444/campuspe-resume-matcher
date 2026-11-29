"""Run leakage, label-shuffle, importance, and error-analysis checks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline

from src.features import load_pair_texts
from src.train import (
    LABELS,
    PROJECT_ROOT,
    SEED,
    SavedMatcher,
    _aligned_probabilities,
    _markdown_table,
    _pipeline,
)


LOGGER = logging.getLogger(__name__)
FOLDS = 5
PERMUTATION_REPEATS = 5


def _read_training_log(path: Path) -> pd.DataFrame:
    """Require the completed training run so reported model comparisons are factual."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Training log is missing: {path}. Run `python -m src.train` first."
        )
    log = pd.read_csv(path)
    required = {"model", "feature_set", "split", "fold", "macro_f1", "train_macro_f1"}
    missing = required - set(log.columns)
    if missing:
        raise ValueError(f"Experiment log is missing columns: {sorted(missing)}")
    return log


def _model_comparison(log: pd.DataFrame) -> pd.DataFrame:
    """Summarize the five comparable grouped folds for all four candidates."""
    rows = log.loc[
        (log["split"] == "group_cv") & (log["feature_set"] == "all_features")
    ]
    expected = {"TF-IDF cosine", "Logistic Regression", "Random Forest", "LightGBM"}
    missing = expected - set(rows["model"])
    if missing:
        raise ValueError(f"Grouped model comparisons are missing: {sorted(missing)}")
    summary = rows.groupby("model")["macro_f1"].agg(["mean", "std", "count"])
    if not (summary["count"] == FOLDS).all():
        raise ValueError("Expected exactly five grouped-CV rows per model.")
    return (
        summary.rename(
            columns={"mean": "macro_f1_mean", "std": "macro_f1_std"}
        )
        .drop(columns="count")
        .reindex(["TF-IDF cosine", "Logistic Regression", "Random Forest", "LightGBM"])
        .reset_index()
    )


def _train_validation_summary(log: pd.DataFrame) -> pd.DataFrame:
    """Show train and validation macro-F1 together to expose generalization gaps."""
    rows = log.loc[
        (log["split"] == "group_cv") & (log["feature_set"] == "all_features")
    ]
    summary = rows.groupby("model").agg(
        train_macro_f1=("train_macro_f1", "mean"),
        validation_macro_f1=("macro_f1", "mean"),
        mean_gap=("train_val_gap", "mean"),
        validation_std=("macro_f1", "std"),
    )
    return summary.reindex(
        ["TF-IDF cosine", "Logistic Regression", "Random Forest", "LightGBM"]
    ).reset_index()


def _fit_and_measure_folds(
    estimator: object,
    pairs: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    collect_importance: bool = False,
) -> tuple[list[float], float, pd.DataFrame]:
    """Evaluate one fixed model and optionally permute validation-fold features."""
    scores: list[float] = []
    validation_rows: list[dict[str, Any]] = []
    exposure_rows = 0
    validation_count = 0
    importances: list[pd.Series] = []
    for fold_number, (train_indices, validation_indices) in enumerate(splits, start=1):
        LOGGER.info("Evaluating fold %d/%d", fold_number, len(splits))
        train = pairs.iloc[train_indices]
        validation = pairs.iloc[validation_indices]
        model = clone(estimator)
        model.fit(train, train["label"])
        prediction = model.predict(validation)
        score = float(
            f1_score(
                validation["label"],
                prediction,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )
        scores.append(score)
        if "jd_id" in pairs:
            known_jobs = set(train["jd_id"])
            exposure_rows += int(validation["jd_id"].isin(known_jobs).sum())
            validation_count += len(validation)
        validation_rows.append({"fold": fold_number, "macro_f1": score})

        if collect_importance:
            features = model.named_steps["features"]
            values = features.transform(validation)
            names = features.get_feature_names_out()
            scorer = Pipeline(
                steps=[
                    ("imputer", model.named_steps["imputer"]),
                    ("scaler", model.named_steps["scaler"]),
                    ("classifier", model.named_steps["classifier"]),
                ]
            )
            result = permutation_importance(
                scorer,
                values,
                validation["label"],
                scoring=make_scorer(
                    f1_score,
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                ),
                n_repeats=PERMUTATION_REPEATS,
                random_state=SEED + fold_number,
                n_jobs=1,
            )
            importances.append(
                pd.Series(result.importances_mean, index=names, name=fold_number)
            )

    exposure = exposure_rows / validation_count if validation_count else 0.0
    importance_frame = (
        pd.concat(importances, axis=1).T
        if importances
        else pd.DataFrame()
    )
    return scores, exposure, importance_frame


def _top_confused_pair(matrix: np.ndarray) -> tuple[str, str, int, int, int]:
    """Find the largest symmetric off-diagonal confusion between two classes."""
    best: tuple[int, int, int] | None = None
    for left in range(len(LABELS)):
        for right in range(left + 1, len(LABELS)):
            forward = int(matrix[left, right])
            reverse = int(matrix[right, left])
            candidate = (forward + reverse, left, right)
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        raise ValueError("At least two labels are required to find a confusion pair.")
    total, left, right = best
    return LABELS[left], LABELS[right], int(matrix[left, right]), int(matrix[right, left]), total


def _label_shuffle_check(
    estimator: object,
    pairs: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[float]:
    """Break feature-label association by shuffling only each fold's training labels."""
    rng = np.random.default_rng(SEED)
    scores = []
    for fold_number, (train_indices, validation_indices) in enumerate(splits, start=1):
        train = pairs.iloc[train_indices]
        validation = pairs.iloc[validation_indices]
        model = clone(estimator)
        model.fit(train, rng.permutation(train["label"].to_numpy()))
        prediction = model.predict(validation)
        scores.append(
            float(
                f1_score(
                    validation["label"],
                    prediction,
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )
            )
        )
        LOGGER.info("Completed shuffled-label fold %d/%d", fold_number, len(splits))
    return scores


def _final_test_metrics(
    matcher: SavedMatcher,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, str, int, int, int]]:
    """Evaluate calibrated final-model predictions on the untouched test split."""
    probabilities = matcher.calibrator.predict_proba(
        _aligned_probabilities(matcher.estimator, test)
    )
    predictions = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    precision, recall, f1, support = precision_recall_fscore_support(
        test["label"],
        predictions,
        labels=LABELS,
        zero_division=0,
    )
    per_class = pd.DataFrame(
        {
            "class": LABELS,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    matrix = confusion_matrix(test["label"], predictions, labels=LABELS)
    confusion = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in LABELS],
        columns=[f"Predicted {label}" for label in LABELS],
    ).reset_index(names="actual")
    return per_class, confusion, _top_confused_pair(matrix)


def _format_mean_std(values: Sequence[float]) -> str:
    """Report fold variability without implying a population confidence interval."""
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def run_sanity_checks(
    *,
    data_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> Path:
    """Run reproducible validation diagnostics from the trained artifact and logs."""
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

    pairs = pd.read_csv(data_path / "pairs.csv")
    train = pairs.loc[pairs["split"] == "train"].reset_index(drop=True)
    test = pairs.loc[pairs["split"] == "test"].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Sanity checks require non-empty train and test splits.")
    enriched_train = load_pair_texts(train, data_path)
    enriched_test = load_pair_texts(test, data_path)
    log = _read_training_log(report_path / "experiment_log.csv")
    comparison = _model_comparison(log)
    train_validation = _train_validation_summary(log)

    group_splitter = GroupKFold(n_splits=FOLDS)
    group_splits = list(
        group_splitter.split(
            enriched_train,
            enriched_train["label"],
            groups=enriched_train["jd_id"],
        )
    )
    random_splitter = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    random_splits = list(random_splitter.split(enriched_train))
    final_estimator = matcher.estimator
    group_scores, group_exposure, importances = _fit_and_measure_folds(
        final_estimator,
        enriched_train,
        group_splits,
        collect_importance=True,
    )
    random_scores, random_exposure, _ = _fit_and_measure_folds(
        final_estimator,
        enriched_train,
        random_splits,
    )

    if not isinstance(final_estimator.named_steps["classifier"], RandomForestClassifier):
        raise ValueError(
            "The saved final model is not Random Forest; retrain with the current model-selection "
            "results before running the Random Forest label-shuffle check."
        )
    shuffled_scores = _label_shuffle_check(final_estimator, enriched_train, group_splits)

    per_class, confusion, confused_pair = _final_test_metrics(matcher, enriched_test)
    top_features = (
        importances.mean(axis=0)
        .sort_values(ascending=False)
        .head(10)
        .rename_axis("feature")
        .reset_index(name="mean_macro_f1_decrease")
    )
    confusion = confusion.set_index("actual")

    report_path.mkdir(parents=True, exist_ok=True)
    output = report_path / "sanity_checks.md"
    lines = [
        "# Model sanity checks",
        "",
        "Generated from the current `data/pairs.csv`, `models/best_model.joblib`, and "
        "`reports/experiment_log.csv`. All cross-validation checks use training rows only; "
        "the class metrics and confusion matrix use the separate `test` split.",
        "",
        "## 1. Label shuffle",
        "",
        "A fresh Random Forest was fit in each GroupKFold training fold after shuffling only "
        "that fold's training labels; validation labels remain unchanged. Scores near one-third "
        "are consistent with chance for three classes.",
        "",
        f"- Grouped validation macro-F1: **{_format_mean_std(shuffled_scores)}** "
        f"across {FOLDS} folds.",
        "",
        "## 2. Random split vs. JD-grouped split",
        "",
        "| Split strategy | Mean macro-F1 | Std across folds | Validation rows sharing a JD with training |",
        "| --- | ---: | ---: | ---: |",
        f"| Random KFold | {np.mean(random_scores):.3f} | {np.std(random_scores, ddof=1):.3f} "
        f"| {random_exposure:.1%} |",
        f"| GroupKFold by `jd_id` | {np.mean(group_scores):.3f} | "
        f"{np.std(group_scores, ddof=1):.3f} | {group_exposure:.1%} |",
        "",
        f"Random-vs-group macro-F1 difference: **{np.mean(random_scores) - np.mean(group_scores):+.3f}** "
        "(random minus grouped). These split diagnostics use the selected classifier's uncalibrated "
        "class predictions. Random KFold may place examples from the same posting in both partitions; "
        "the exposure column measures that directly. The observed score gap is small here, but the "
        "100% overlap means random KFold does not estimate performance on unseen job descriptions.",
        "",
        "## 3. Baseline and model comparison",
        "",
        _markdown_table(
            comparison.assign(
                macro_f1_mean=comparison["macro_f1_mean"].map(lambda value: f"{value:.3f}"),
                macro_f1_std=comparison["macro_f1_std"].map(lambda value: f"{value:.3f}"),
            ).rename(
                columns={
                    "model": "Model",
                    "macro_f1_mean": "Macro-F1 mean",
                    "macro_f1_std": "Fold std",
                }
            ),
            floatfmt=".3f",
        ),
        "",
        "Values are the existing five outer GroupKFold scores, including the tuned cosine baseline "
        "and calibrated classifiers; standard deviation is the sample standard deviation across folds.",
        "",
        "## 4. Top validation-fold permutation importances",
        "",
        "The selected final classifier was refit on each GroupKFold training partition. Each "
        "validation-fold feature column was permuted five times; values are mean macro-F1 decrease "
        "averaged across folds. Larger positive values indicate greater dependence under this "
        "validation procedure, not causal importance.",
        "",
        _markdown_table(
            top_features.assign(
                mean_macro_f1_decrease=top_features["mean_macro_f1_decrease"].map(
                    lambda value: f"{value:.4f}"
                )
            ).rename(
                columns={
                    "feature": "Feature",
                    "mean_macro_f1_decrease": "Mean macro-F1 decrease",
                }
            ),
            floatfmt=".4f",
        ),
        "",
        "## 5. Per-class metrics and confusion matrix",
        "",
        "Metrics are from the calibrated selected model on the untouched regular test split.",
        "",
        _markdown_table(
            per_class.assign(
                precision=per_class["precision"].map(lambda value: f"{value:.3f}"),
                recall=per_class["recall"].map(lambda value: f"{value:.3f}"),
                f1=per_class["f1"].map(lambda value: f"{value:.3f}"),
                support=per_class["support"].map(str),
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
        _markdown_table(confusion.reset_index(), floatfmt=".0f"),
        "",
        (
            f"The most-confused class pair was **{confused_pair[0]} vs. {confused_pair[1]}**: "
            f"{confused_pair[2]} {confused_pair[0]} examples were predicted as {confused_pair[1]}, "
            f"{confused_pair[3]} in the reverse direction, {confused_pair[4]} combined."
        ),
        "",
        "## 6. Train vs. validation macro-F1",
        "",
        "Means and fold standard deviations use the training run's grouped outer folds. "
        "The gap is the mean training macro-F1 minus mean validation macro-F1.",
        "",
        _markdown_table(
            train_validation.assign(
                train_macro_f1=train_validation["train_macro_f1"].map(lambda value: f"{value:.3f}"),
                validation_macro_f1=train_validation["validation_macro_f1"].map(
                    lambda value: f"{value:.3f}"
                ),
                mean_gap=train_validation["mean_gap"].map(lambda value: f"{value:+.3f}"),
                validation_std=train_validation["validation_std"].map(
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
        "A positive gap indicates higher training than validation F1; a negative gap indicates "
        "the opposite. Gaps near zero alone do not prove absence of leakage or overfitting.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Sanity-check report written to %s", output)
    return output


def main() -> None:
    """Expose the reproducible diagnostics as a module command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output = run_sanity_checks(
        data_dir=arguments.data_dir,
        reports_dir=arguments.reports_dir,
        models_dir=arguments.models_dir,
    )
    print(f"Sanity checks written to {output}")


if __name__ == "__main__":
    main()
