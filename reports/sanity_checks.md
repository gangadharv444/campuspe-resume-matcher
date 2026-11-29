# Model sanity checks

Generated from the current `data/pairs.csv`, `models/best_model.joblib`, and `reports/experiment_log.csv`. All cross-validation checks use training rows only; the class metrics and confusion matrix use the separate `test` split.

## 1. Label shuffle

A fresh Random Forest was fit in each GroupKFold training fold after shuffling only that fold's training labels; validation labels remain unchanged. Scores near one-third are consistent with chance for three classes.

- Grouped validation macro-F1: **0.330 ± 0.022** across 5 folds.

## 2. Random split vs. JD-grouped split

| Split strategy | Mean macro-F1 | Std across folds | Validation rows sharing a JD with training |
| --- | ---: | ---: | ---: |
| Random KFold | 0.901 | 0.006 | 100.0% |
| GroupKFold by `jd_id` | 0.900 | 0.013 | 0.0% |

Random-vs-group macro-F1 difference: **+0.001** (random minus grouped). These split diagnostics use the selected classifier's uncalibrated class predictions. Random KFold may place examples from the same posting in both partitions; the exposure column measures that directly. The observed score gap is small here, but the 100% overlap means random KFold does not estimate performance on unseen job descriptions.

## 3. Baseline and model comparison

| Model               | Macro-F1 mean | Fold std |
| ------------------- | ------------- | -------- |
| TF-IDF cosine       | 0.630         | 0.036    |
| Logistic Regression | 0.877         | 0.010    |
| Random Forest       | 0.892         | 0.006    |
| LightGBM            | 0.899         | 0.011    |

Values are the existing five outer GroupKFold scores, including the tuned cosine baseline and calibrated classifiers; standard deviation is the sample standard deviation across folds.

## 4. Top validation-fold permutation importances

The selected final classifier was refit on each GroupKFold training partition. Each validation-fold feature column was permuted five times; values are mean macro-F1 decrease averaged across folds. Larger positive values indicate greater dependence under this validation procedure, not causal importance.

| Feature                  | Mean macro-F1 decrease |
| ------------------------ | ---------------------- |
| mandatory_skill_coverage | 0.2679                 |
| role_family_similarity   | 0.1914                 |
| education_match          | 0.0594                 |
| related_skill_coverage   | 0.0457                 |
| experience_ratio         | 0.0440                 |
| weighted_skill_overlap   | 0.0434                 |
| skill_jaccard            | 0.0234                 |
| tfidf_cosine             | 0.0067                 |
| resume_length_words      | 0.0035                 |
| title_similarity         | 0.0018                 |

## 5. Per-class metrics and confusion matrix

Metrics are from the calibrated selected model on the untouched regular test split.

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.968     | 0.909  | 0.938 | 331     |
| Partially Suitable | 0.869     | 0.869  | 0.869 | 327     |
| Suitable           | 0.898     | 0.957  | 0.926 | 302     |

Confusion matrix (rows are actual; columns are predicted):

| actual                    | Predicted Unsuitable | Predicted Partially Suitable | Predicted Suitable |
| ------------------------- | -------------------- | ---------------------------- | ------------------ |
| Actual Unsuitable         | 301                  | 30                           | 0                  |
| Actual Partially Suitable | 10                   | 284                          | 33                 |
| Actual Suitable           | 0                    | 13                           | 289                |

The most-confused class pair was **Partially Suitable vs. Suitable**: 33 Partially Suitable examples were predicted as Suitable, 13 in the reverse direction, 46 combined.

## 6. Train vs. validation macro-F1

Means and fold standard deviations use the training run's grouped outer folds. The gap is the mean training macro-F1 minus mean validation macro-F1.

| Model               | Train macro-F1 | Validation macro-F1 | Train minus validation | Validation fold std |
| ------------------- | -------------- | ------------------- | ---------------------- | ------------------- |
| TF-IDF cosine       | 0.631          | 0.630               | +0.001                 | 0.036               |
| Logistic Regression | 0.886          | 0.877               | +0.009                 | 0.010               |
| Random Forest       | 0.934          | 0.892               | +0.042                 | 0.006               |
| LightGBM            | 0.916          | 0.899               | +0.017                 | 0.011               |

A positive gap indicates higher training than validation F1; a negative gap indicates the opposite. Gaps near zero alone do not prove absence of leakage or overfitting.
