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

The selected LightGBM achieved grouped-CV macro-F1 of 0.899, regular-test
macro-F1 of 0.911, and unseen-family macro-F1 of 0.884. Its measured regular
test accuracy was 0.910, not 98%. The regular test split changed with the
seniority-balancing fix, so comparison with the archived v1 test result is not
direct. These metrics measure agreement with synthetic labels only; see
[reports/evaluation.md](reports/evaluation.md) and
[reports/sanity_checks.md](reports/sanity_checks.md).

## Setup and run

The environment used to validate this project is Python 3.13.5. Python 3.10+
is the intended minimum. From the repository root, install the pinned core
dependencies, generate the dataset, train the model, and write the evaluation
report:

```shell
python -m pip install -r requirements.txt
python -m src.generate_data
python -m src.train
python -m src.evaluate
```

`python -m src.eda` generates the EDA report and figures, and
`python -m pytest -q` runs the tests. Equivalent shortcuts are available as
`make data`, `make train`, `make evaluate`, `make eda`, and `make test`.

## Run the UI

After installing dependencies and ensuring that `models/best_model.joblib`
exists, start Streamlit without Make:

```shell
python -m streamlit run app/streamlit_app.py
```

The UI accepts pasted resume text or a PDF, supports good-match and
clear-mismatch examples, and displays reliability notes and the raw prediction
JSON.

## Prediction API

The public prediction function is:

```python
from src.predict import predict

result = predict(resume_text, job_description)
```

It returns a JSON-serializable dictionary containing score, suitability,
confidence, skill evidence, experience and education assessments, explanation,
warnings, and reliability. Missing candidate information is reported as
unverified, not as a confirmed mismatch. Unsupported skill terms and
non-English text can reduce extraction coverage; overlong input is truncated
and flagged.

This is a captured result from running `python scripts/try_predict.py` with the
included in-progress Data Analyst example and the local trained model:

```json
{
  "score": 78,
  "raw_score": 78.41710712675707,
  "suitability": "Suitable",
  "confidence": 0.9897893736758989,
  "matched_skills": [
    "Python",
    "SQL",
    "Tableau"
  ],
  "missing_mandatory_skills": [],
  "unverified_requirements": [],
  "experience_assessment": {
    "required_years": null,
    "candidate_years": null,
    "status": "unknown"
  },
  "qualification_assessment": {
    "required": "bachelor",
    "candidate": "bachelor",
    "in_progress": true,
    "status": "meets",
    "note": "The job description accepts candidates currently pursuing the degree."
  },
  "explanation": "The strongest tree-model signals were Matched 3 of 3 recognised mandatory skills; mandatory-skill coverage was 100% (supports this rating); resume/JD text similarity was 39% (supports this rating); weighted skill overlap was 1.00 (supports this rating).",
  "warnings": [],
  "reliable": true,
  "reliability_notes": []
}
```

## Dependencies

Core package versions are pinned in [requirements.txt](requirements.txt):
joblib, LightGBM, NumPy, pandas, pdfplumber, RapidFuzz, scikit-learn, SciPy,
SHAP, Streamlit, Matplotlib, seaborn, and pytest. spaCy is not used by the
Python source.

Sentence embeddings are optional and off by default. To install the optional
package, run `python -m pip install -r requirements-optional.txt`. Pair
features can compute cached all-MiniLM-L6-v2 embeddings when explicitly
enabled, but the committed training configuration and selected classifier
exclude them. Use of embedding features requires the model to be available
locally; inference with the default selected classifier makes no paid API or
external model calls.

The tested environment and measured prediction timing were:

- Python version: **3.13.5** (`.venv` interpreter).
- `python scripts/benchmark_predict.py`: mean **32.66 ms** and p95 **33.22 ms**
  over its warm-up followed by **20** calls. These timings depend on the
  machine and local model artifact.

## Score meaning

`raw_score` is the unrounded expected score from calibrated class probabilities
and training-set class-score averages. The returned integer `score` is rounded
and clipped to the band for the probability-selected `suitability`, so its band
always agrees with the predicted class.

| Returned score band | `suitability` | Interpretation |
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
| Optional dependencies | [requirements-optional.txt](requirements-optional.txt) |
| Project guidance | [Copilot instructions](.github/copilot-instructions.md) |
| Generated data | [Dataset documentation](data/README.md), [pair labels](data/pairs.csv), [resume texts](data/resumes/), [job descriptions](data/jds/) |
| Taxonomy and preprocessing | [skills taxonomy](src/skills_taxonomy.py), [data generator](src/generate_data.py), [preprocessing](src/preprocess.py), [pair features](src/features.py) |
| Modeling and analysis code | [EDA](src/eda.py), [training](src/train.py), [sanity checks](src/sanity_checks.py), [evaluation](src/evaluate.py), [prediction API](src/predict.py) |
| User interface | [Streamlit app](app/streamlit_app.py) |
| Example inputs | [Good-match resume](app/examples/good_match_resume.txt), [good-match JD](app/examples/good_match_jd.txt), [in-progress analyst resume](app/examples/analyst_in_progress_resume.txt), [analyst internship JD](app/examples/analyst_intern_jd.txt), [clear-mismatch resume](app/examples/clear_mismatch_resume.txt), [clear-mismatch JD](app/examples/clear_mismatch_jd.txt) |
| Runnable scripts | [Prediction example](scripts/try_predict.py), [latency benchmark](scripts/benchmark_predict.py) |
| Trained artifact | [Selected model](models/best_model.joblib) |
| Notebook | [EDA notebook](notebooks/eda.ipynb) |
| Tests | [Data generation](tests/test_data_generation.py), [EDA](tests/test_eda.py), [preprocessing and features](tests/test_preprocess_features.py), [training](tests/test_train.py), [sanity checks](tests/test_sanity_checks.py), [evaluation](tests/test_evaluate.py), [prediction](tests/test_predict.py) |
| Reports | [EDA findings](reports/eda_findings.md), [feature reference](reports/feature_list.md), [experiment log](reports/experiment_log.csv), [model comparison](reports/model_comparison.md), [sanity checks](reports/sanity_checks.md), [evaluation](reports/evaluation.md), [critical thinking](reports/critical_thinking.md) |
| Archived v1 reports | [v1 experiment log](reports/archive_v1/experiment_log.csv), [v1 model comparison](reports/archive_v1/model_comparison.md), [v1 evaluation](reports/archive_v1/evaluation.md) |
| Archived v2 pre-retrain log | [v2 experiment log](reports/archive_v2/experiment_log.csv) |
| EDA figures | [Class balance](reports/figures/class_balance.png), [Score by family](reports/figures/score_by_job_family.png), [Feature-label correlations](reports/figures/feature_label_correlations.png), [Mandatory coverage](reports/figures/mandatory_coverage_by_label.png), [TF-IDF and stuffing](reports/figures/tfidf_keyword_stuffing.png), [Missing experience](reports/figures/missing_experience_by_label.png), [Anomalies and outliers](reports/figures/anomalies_outliers.png), [Family composition](reports/figures/family_class_composition.png) |
| Evaluation figures | [Calibration](reports/figures/evaluation_calibration.png), [Learning curve](reports/figures/evaluation_learning_curve.png) |

## AI Usage Disclosure

GitHub Copilot agent mode was used to draft code and documentation. Claude was
used for planning and review. I specified the project scope and acceptance
criteria in detail, including synthetic-data generation, job-description-
grouped validation, leakage prevention, the distinction between missing
information and confirmed mismatches, model evaluation, and robust prediction.
I guided development through step-by-step prompts, reviewed outputs between
stages, and requested additional checks and fixes as results exposed issues.
In manual checks, I noticed that explicitly stated degrees were often returned
as unknown and directed a correction; I also checked prediction outputs and
requested further verification of skills, score/label consistency, and split
behavior. Automated validation was run locally using the data-generation,
training, evaluation, sanity-check, test, and prediction commands documented
in this repository; the displayed JSON was captured from an actual prediction
run. Issues found and fixed included degree extraction, transition resumes
being assigned the source rather than destination role family, project
evidence not being counted by the contextual-skill feature, and explanation
failures needing a visible fallback.
