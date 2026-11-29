# Model sanity checks

Generated from the current `data/pairs.csv`, `models/best_model.joblib`, and `reports/experiment_log.csv`. All cross-validation checks use training rows only; the class metrics and confusion matrix use the separate `test` split.

## 1. Label shuffle

A fresh Random Forest was fit in each GroupKFold training fold after shuffling only that fold's training labels; validation labels remain unchanged. Scores near one-third are consistent with chance for three classes.

- Grouped validation macro-F1: **0.349 ± 0.040** across 5 folds.

## 2. Random split vs. JD-grouped split

| Split strategy | Mean macro-F1 | Std across folds | Validation rows sharing a JD with training |
| --- | ---: | ---: | ---: |
| Random KFold | 0.900 | 0.009 | 100.0% |
| GroupKFold by `jd_id` | 0.899 | 0.021 | 0.0% |

Random-vs-group macro-F1 difference: **+0.001** (random minus grouped). These split diagnostics use the selected classifier's uncalibrated class predictions. Random KFold may place examples from the same posting in both partitions; the exposure column measures that directly. The observed score gap is small here, but the 100% overlap means random KFold does not estimate performance on unseen job descriptions.

## 3. Baseline and model comparison

| Model               | Macro-F1 mean | Fold std |
| ------------------- | ------------- | -------- |
| TF-IDF cosine       | 0.640         | 0.010    |
| Logistic Regression | 0.884         | 0.018    |
| Random Forest       | 0.899         | 0.018    |
| LightGBM            | 0.893         | 0.019    |

Values are the existing five outer GroupKFold scores, including the tuned cosine baseline and calibrated classifiers; standard deviation is the sample standard deviation across folds.

## 4. Top validation-fold permutation importances

The selected final classifier was refit on each GroupKFold training partition. Each validation-fold feature column was permuted five times; values are mean macro-F1 decrease averaged across folds. Larger positive values indicate greater dependence under this validation procedure, not causal importance.

| Feature                       | Mean macro-F1 decrease |
| ----------------------------- | ---------------------- |
| role_family_similarity        | 0.1979                 |
| education_match               | 0.0376                 |
| experience_ratio              | 0.0289                 |
| mandatory_skill_coverage      | 0.0254                 |
| missing_mandatory_skill_count | 0.0082                 |
| tfidf_cosine                  | 0.0070                 |
| related_skill_coverage        | 0.0024                 |
| skill_density                 | 0.0010                 |
| resume_length_words           | 0.0005                 |
| matched_preferred_skill_count | 0.0003                 |

## 5. Per-class metrics and confusion matrix

Metrics are from the calibrated selected model on the untouched regular test split.

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.950     | 0.875  | 0.911 | 328     |
| Partially Suitable | 0.845     | 0.815  | 0.830 | 341     |
| Suitable           | 0.851     | 0.962  | 0.903 | 291     |

Confusion matrix (rows are actual; columns are predicted):

| actual                    | Predicted Unsuitable | Predicted Partially Suitable | Predicted Suitable |
| ------------------------- | -------------------- | ---------------------------- | ------------------ |
| Actual Unsuitable         | 287                  | 40                           | 1                  |
| Actual Partially Suitable | 15                   | 278                          | 48                 |
| Actual Suitable           | 0                    | 11                           | 280                |

The most-confused class pair was **Partially Suitable vs. Suitable**: 48 Partially Suitable examples were predicted as Suitable, 11 in the reverse direction, 59 combined.

## 6. Train vs. validation macro-F1

Means and fold standard deviations use the training run's grouped outer folds. The gap is the mean training macro-F1 minus mean validation macro-F1.

| Model               | Train macro-F1 | Validation macro-F1 | Train minus validation | Validation fold std |
| ------------------- | -------------- | ------------------- | ---------------------- | ------------------- |
| TF-IDF cosine       | 0.639          | 0.640               | -0.001                 | 0.010               |
| Logistic Regression | 0.889          | 0.884               | +0.005                 | 0.018               |
| Random Forest       | 0.920          | 0.899               | +0.021                 | 0.018               |
| LightGBM            | 0.999          | 0.893               | +0.105                 | 0.019               |

A positive gap indicates higher training than validation F1; a negative gap indicates the opposite. Gaps near zero alone do not prove absence of leakage or overfitting.
