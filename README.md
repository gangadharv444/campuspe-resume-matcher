# Resume-Job Suitability Matcher

This repository contains a reproducible, local demonstration that compares
resume text with job descriptions using a trained classifier, calibrated
probabilities, taxonomy-based skill extraction, and interpretable evidence. It
uses synthetic data only: it is not a hiring decision, a measure of job
performance, or a validated employment assessment.

The default seed-42 data run creates 150 job descriptions, 1,500 resumes, and
6,000 resume-JD pairs. Whole job-description groups are kept separate across
the train and regular test splits. Design and operations are held out as
unseen job families. See [data/README.md](data/README.md) for generation,
labeling, data-quality checks, and limitations.

The selected Random Forest achieved grouped-CV macro-F1 of 0.912, regular-test
macro-F1 of 0.902, and unseen-family macro-F1 of 0.894. Its measured regular
test accuracy was 0.901, not 98%; the evaluation details and sanity checks are
in [reports/evaluation.md](reports/evaluation.md) and
[reports/sanity_checks.md](reports/sanity_checks.md). These numbers measure
agreement with synthetic labels only.

## Setup and run

Use Python 3.10 or newer. From the repository root, install the declared
dependencies and run the complete workflow:

```shell
python -m pip install -r requirements.txt
make data train evaluate app
```

The targets run in order: `data` generates the corpus, `train` fits and saves
the selected model, `evaluate` writes evaluation reports, and `app` starts the
Streamlit interface. `make eda` generates the exploratory analysis and
`make test` runs the test suite. For an existing generated dataset and model,
the app can be started directly with `make app`.

The public prediction function is:

```python
from src.predict import predict

result = predict(resume_text, job_description)
```

It returns a JSON-serializable dictionary containing the score, suitability,
confidence, skill evidence, experience and education assessments, explanation,
and warnings. PDF uploads are parsed locally. Missing candidate information is
reported as unverified, not as a confirmed mismatch. Unsupported skill terms
and non-English text can reduce extraction coverage; overlong input is
truncated and flagged.

## Dependencies

Dependencies are listed in [requirements.txt](requirements.txt): pandas,
NumPy, scikit-learn, LightGBM, sentence-transformers, spaCy, RapidFuzz,
pdfplumber, Streamlit, Matplotlib, seaborn, SciPy, joblib, pytest, and SHAP.
There are no paid APIs or external model calls in prediction. The current
trained classifier excludes sentence-embedding features; enabling those
features requires the sentence-transformer model to be available locally.

## Score meaning

The returned integer score is computed from calibrated class probabilities
and training-set class-score averages. The bands below describe the
synthetic label-generation thresholds, not guaranteed boundaries for the
classifier's predicted class. `suitability` is selected by the largest
calibrated class probability, so it may not always match the score band.

| Score | Synthetic label range | Interpretation |
| ---: | --- | --- |
| 70-100 | Suitable | Stronger overall match on the generated criteria |
| 45-69 | Partially Suitable | Mixed or partial evidence on the generated criteria |
| 0-44 | Unsuitable | Weaker overall match on the generated criteria |

`confidence` is the maximum calibrated class probability, not a probability
of job performance. Review the explanation and warnings, particularly when
extraction or candidate information is incomplete.

## Assumptions and limitations

- Labels are generated from hidden skill, experience, qualification, and
  domain attributes with intentional noise. They do not represent real hiring
  outcomes or human-reviewed ground truth.
- Skill aliases, fuzzy matching, related-skill groups, job families, and
  education equivalencies are curated simplifications. Real job language is
  broader and changes over time.
- The final model relies strongly on role-family similarity, and performance
  differs between the held-out design and operations families. A grouped
  synthetic hold-out does not establish real-world generalization or fairness.
- The data does not represent protected groups, regional qualifications, or
  the full range of resume formats and languages. Do not use this model to
  screen real applicants.
- Fixes informed by held-out error analysis are measured on those same
  held-out pair IDs; their before/after scores are diagnostic, not a substitute
  for a newly locked evaluation set.

Further experimental analysis, including monitoring recommendations and
mitigations, is in [reports/critical_thinking.md](reports/critical_thinking.md).

## Repository structure and deliverables

| Area | Deliverables |
| --- | --- |
| Setup | [Makefile](Makefile), [requirements.txt](requirements.txt) |
| Project guidance | [Copilot instructions](.github/copilot-instructions.md) |
| Generated data | [Dataset documentation](data/README.md), [pair labels](data/pairs.csv), [resume texts](data/resumes/), [job descriptions](data/jds/) |
| Taxonomy and preprocessing | [skills taxonomy](src/skills_taxonomy.py), [data generator](src/generate_data.py), [preprocessing](src/preprocess.py), [pair features](src/features.py) |
| Modeling and analysis code | [EDA](src/eda.py), [training](src/train.py), [sanity checks](src/sanity_checks.py), [evaluation](src/evaluate.py), [prediction API](src/predict.py) |
| User interface | [Streamlit app](app/streamlit_app.py) |
| Trained artifact | [Selected model](models/best_model.joblib) |
| Notebook | [EDA notebook](notebooks/eda.ipynb) |
| Tests | [Data generation](tests/test_data_generation.py), [EDA](tests/test_eda.py), [preprocessing and features](tests/test_preprocess_features.py), [training](tests/test_train.py), [sanity checks](tests/test_sanity_checks.py), [evaluation](tests/test_evaluate.py), [prediction](tests/test_predict.py) |
| Reports | [EDA findings](reports/eda_findings.md), [feature reference](reports/feature_list.md), [experiment log](reports/experiment_log.csv), [model comparison](reports/model_comparison.md), [sanity checks](reports/sanity_checks.md), [evaluation](reports/evaluation.md), [critical thinking](reports/critical_thinking.md) |
| EDA figures | [Class balance](reports/figures/class_balance.png), [Score by family](reports/figures/score_by_job_family.png), [Feature-label correlations](reports/figures/feature_label_correlations.png), [Mandatory coverage](reports/figures/mandatory_coverage_by_label.png), [TF-IDF and stuffing](reports/figures/tfidf_keyword_stuffing.png), [Missing experience](reports/figures/missing_experience_by_label.png), [Anomalies and outliers](reports/figures/anomalies_outliers.png), [Family composition](reports/figures/family_class_composition.png) |
| Evaluation figures | [Calibration](reports/figures/evaluation_calibration.png), [Learning curve](reports/figures/evaluation_learning_curve.png) |

## AI Usage Disclosure

GitHub Copilot and Claude were used for code and documentation drafting; all
results were independently run and validated by me.
