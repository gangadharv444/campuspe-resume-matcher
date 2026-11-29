# Model sanity checks

Generated from the current `data/pairs.csv`, `models/best_model.joblib`, and `reports/experiment_log.csv`. All cross-validation checks use training rows only; the class metrics and confusion matrix use the separate `test` split.

## 1. Label shuffle

A fresh Random Forest was fit in each GroupKFold training fold after shuffling only that fold's training labels; validation labels remain unchanged. Scores near one-third are consistent with chance for three classes.

- Grouped validation macro-F1: **0.342 ± 0.035** across 5 folds.

## 2. Random split vs. JD-grouped split

| Split strategy | Mean macro-F1 | Std across folds | Validation rows sharing a JD with training |
| --- | ---: | ---: | ---: |
| Random KFold | 0.915 | 0.009 | 100.0% |
| GroupKFold by `jd_id` | 0.913 | 0.020 | 0.0% |

Random-vs-group macro-F1 difference: **+0.002** (random minus grouped). These split diagnostics use the selected classifier's uncalibrated class predictions. Random KFold may place examples from the same posting in both partitions; the exposure column measures that directly. The observed score gap is small here, but the 100% overlap means random KFold does not estimate performance on unseen job descriptions.

## 3. Baseline and model comparison

| Model               | Macro-F1 mean | Fold std |
| ------------------- | ------------- | -------- |
| TF-IDF cosine       | 0.640         | 0.010    |
| Logistic Regression | 0.899         | 0.019    |
| Random Forest       | 0.912         | 0.020    |
| LightGBM            | 0.905         | 0.018    |

Values are the existing five outer GroupKFold scores, including the tuned cosine baseline and calibrated classifiers; standard deviation is the sample standard deviation across folds.

## 4. Top validation-fold permutation importances

The selected final classifier was refit on each GroupKFold training partition. Each validation-fold feature column was permuted five times; values are mean macro-F1 decrease averaged across folds. Larger positive values indicate greater dependence under this validation procedure, not causal importance.

| Feature                       | Mean macro-F1 decrease |
| ----------------------------- | ---------------------- |
| role_family_similarity        | 0.1929                 |
| education_match               | 0.0539                 |
| experience_ratio              | 0.0299                 |
| tfidf_cosine                  | 0.0042                 |
| missing_mandatory_skill_count | 0.0019                 |
| matched_mandatory_skill_count | 0.0019                 |
| related_skill_coverage        | 0.0014                 |
| resume_length_chars           | 0.0012                 |
| matched_preferred_skill_count | 0.0010                 |
| education_missing             | 0.0009                 |

## 5. Per-class metrics and confusion matrix

Metrics are from the calibrated selected model on the untouched regular test split.

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.949     | 0.905  | 0.927 | 328     |
| Partially Suitable | 0.873     | 0.848  | 0.860 | 341     |
| Suitable           | 0.883     | 0.959  | 0.919 | 291     |

Confusion matrix (rows are actual; columns are predicted):

| actual                    | Predicted Unsuitable | Predicted Partially Suitable | Predicted Suitable |
| ------------------------- | -------------------- | ---------------------------- | ------------------ |
| Actual Unsuitable         | 297                  | 30                           | 1                  |
| Actual Partially Suitable | 16                   | 289                          | 36                 |
| Actual Suitable           | 0                    | 12                           | 279                |

The most-confused class pair was **Partially Suitable vs. Suitable**: 36 Partially Suitable examples were predicted as Suitable, 12 in the reverse direction, 48 combined.

## 6. Train vs. validation macro-F1

Means and fold standard deviations use the training run's grouped outer folds. The gap is the mean training macro-F1 minus mean validation macro-F1.

| Model               | Train macro-F1 | Validation macro-F1 | Train minus validation | Validation fold std |
| ------------------- | -------------- | ------------------- | ---------------------- | ------------------- |
| TF-IDF cosine       | 0.639          | 0.640               | -0.001                 | 0.010               |
| Logistic Regression | 0.898          | 0.899               | -0.001                 | 0.019               |
| Random Forest       | 0.923          | 0.912               | +0.011                 | 0.020               |
| LightGBM            | 0.999          | 0.905               | +0.094                 | 0.018               |

A positive gap indicates higher training than validation F1; a negative gap indicates the opposite. Gaps near zero alone do not prove absence of leakage or overfitting.
