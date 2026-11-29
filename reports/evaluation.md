# Model evaluation

Selected model: **Random Forest**. The report evaluates the regular held-out test set and the separate unseen-family hold-out; neither is used for model selection.

## Held-out evaluation metrics

Raw scores are the unclipped calibrated-probability expectation. Displayed scores are rounded to integers and clipped to the predicted class band (0–44, 45–69, or 70–100).

### Test

- Macro-F1: **0.879**
- Balanced accuracy: **0.877**
- Accuracy: **0.877**
- Raw-score MAE before clipping: **5.79**
- Raw-score Spearman before clipping: **0.889**
- Displayed-score MAE after clipping: **5.76**
- Displayed-score Spearman after clipping: **0.891**
- Score-band disagreement before clipping: **3 / 1200 (0.3%)**
- Score-band disagreement after clipping: **0 / 1200 (0.0%)**
- Multiclass ROC-AUC (OvR macro): **0.941**
- Top-label expected calibration error: **0.052**

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.952     | 0.899  | 0.925 | 328     |
| Partially Suitable | 0.811     | 0.853  | 0.831 | 341     |
| Suitable           | 0.880     | 0.880  | 0.880 | 291     |

Confusion matrix (rows are actual; columns are predicted):

| Actual             | Unsuitable | Partially Suitable | Suitable |
| ------------------ | ---------- | ------------------ | -------- |
| Unsuitable         | 295        | 33                 | 0        |
| Partially Suitable | 15         | 291                | 35       |
| Suitable           | 0          | 35                 | 256      |

### Test Unseen Family

- Macro-F1: **0.863**
- Balanced accuracy: **0.859**
- Accuracy: **0.859**
- Raw-score MAE before clipping: **5.62**
- Raw-score Spearman before clipping: **0.877**
- Displayed-score MAE after clipping: **5.60**
- Displayed-score Spearman after clipping: **0.879**
- Score-band disagreement before clipping: **4 / 1200 (0.3%)**
- Score-band disagreement after clipping: **0 / 1200 (0.0%)**
- Multiclass ROC-AUC (OvR macro): **0.938**
- Top-label expected calibration error: **0.040**

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.947     | 0.835  | 0.888 | 407     |
| Partially Suitable | 0.752     | 0.890  | 0.815 | 419     |
| Suitable           | 0.922     | 0.850  | 0.885 | 374     |

Confusion matrix (rows are actual; columns are predicted):

| Actual             | Unsuitable | Partially Suitable | Suitable |
| ------------------ | ---------- | ------------------ | -------- |
| Unsuitable         | 340        | 67                 | 0        |
| Partially Suitable | 19         | 373                | 27       |
| Suitable           | 0          | 56                 | 318      |

Calibration curves: [evaluation_calibration.png](figures/evaluation_calibration.png)

## Learning curve and over/underfitting

Learning-curve scores use a three-fold GroupKFold on training `jd_id` groups; the feature vectorizer, imputer, and model are refit inside every fold and training size.

| training_rows | train_macro_f1 | train_std | validation_macro_f1 | validation_std |
| ------------- | -------------- | --------- | ------------------- | -------------- |
| 640.000       | 0.921          | 0.009     | 0.878               | 0.012          |
| 1280.000      | 0.915          | 0.003     | 0.889               | 0.012          |
| 1920.000      | 0.919          | 0.002     | 0.894               | 0.009          |
| 2560.000      | 0.922          | 0.004     | 0.897               | 0.012          |

Learning curve: [evaluation_learning_curve.png](figures/evaluation_learning_curve.png)

Train–validation comparison from the five grouped outer folds:

| Model               | Train macro-F1 | Validation macro-F1 | Train minus validation | Validation fold std |
| ------------------- | -------------- | ------------------- | ---------------------- | ------------------- |
| LightGBM            | 0.999          | 0.905               | +0.094                 | 0.018               |
| Logistic Regression | 0.898          | 0.899               | -0.001                 | 0.019               |
| Random Forest       | 0.923          | 0.912               | +0.011                 | 0.020               |
| TF-IDF cosine       | 0.639          | 0.640               | -0.001                 | 0.010               |

A large positive gap suggests overfitting; a near-zero or negative gap can indicate a stable fit or underfitting and must be read with the learning curve.

## Performance by cohort

Cohort macro-F1 uses all three labels, with zero for a class absent from a small cohort. Seniority is parsed only from explicit JD level wording. Resume quality is a visible-text heuristic: missing-info takes precedence when extraction evidence is absent; otherwise buzzwords or a high contextual-skill omission ratio mark noisy resumes.

### Job family and split

| split              | job_family                | n       | macro_f1 | balanced_accuracy |
| ------------------ | ------------------------- | ------- | -------- | ----------------- |
| test               | DevOps and cloud          | 120.000 | 0.899    | 0.899             |
| test               | data and machine learning | 120.000 | 0.843    | 0.840             |
| test               | finance and accounting    | 120.000 | 0.892    | 0.895             |
| test               | human resources           | 120.000 | 0.910    | 0.911             |
| test               | marketing                 | 120.000 | 0.837    | 0.834             |
| test               | sales                     | 120.000 | 0.883    | 0.883             |
| test               | software development      | 120.000 | 0.917    | 0.919             |
| test               | web and frontend          | 120.000 | 0.845    | 0.842             |
| test_unseen_family | design                    | 600.000 | 0.825    | 0.819             |
| test_unseen_family | operations                | 600.000 | 0.900    | 0.898             |

### Seniority

| split              | seniority | n       | macro_f1 | balanced_accuracy |
| ------------------ | --------- | ------- | -------- | ----------------- |
| test               | Entry     | 960.000 | 0.879    | 0.877             |
| test_unseen_family | Associate | 240.000 | 0.845    | 0.841             |
| test_unseen_family | Entry     | 240.000 | 0.878    | 0.878             |
| test_unseen_family | Lead      | 240.000 | 0.837    | 0.832             |
| test_unseen_family | Mid-Level | 240.000 | 0.886    | 0.885             |
| test_unseen_family | Senior    | 240.000 | 0.865    | 0.862             |

### Resume quality

| split              | resume_quality | n       | macro_f1 | balanced_accuracy |
| ------------------ | -------------- | ------- | -------- | ----------------- |
| test               | Clean          | 4.000   | 0.667    | 1.000             |
| test               | Missing-info   | 217.000 | 0.822    | 0.814             |
| test               | Noisy          | 739.000 | 0.893    | 0.893             |
| test_unseen_family | Clean          | 2.000   | 0.222    | 0.500             |
| test_unseen_family | Missing-info   | 254.000 | 0.850    | 0.847             |
| test_unseen_family | Noisy          | 944.000 | 0.867    | 0.862             |

### Held-out unseen families

Overall unseen-family macro-F1: **0.863** on 1200 pairs.

| job_family | n       | macro_f1 | balanced_accuracy |
| ---------- | ------- | -------- | ----------------- |
| design     | 600.000 | 0.825    | 0.819             |
| operations | 600.000 | 0.900    | 0.898             |

## 98% accuracy sanity check

The selected model's measured regular-test accuracy is **0.877**; this is not a 98% claim.
- Label shuffle: grouped validation macro-F1 **0.350 ± 0.027** after shuffling only the training labels.
- Split leakage: random KFold macro-F1 **0.900 ± 0.010** with 100.0% of validation rows sharing a JD with training; GroupKFold macro-F1 **0.899 ± 0.020** with 0.0% JD overlap.
- Trivial majority-class baseline: predicts **Partially Suitable** for every test row; macro-F1 **0.175**, accuracy **0.355**.
The synthetic test set therefore supports neither an unqualified 98% accuracy statement nor random pair-level splitting as an estimate for unseen-JD performance.

## Implemented fixes and before/after measurements

1. Role-family extraction now prefers the destination in explicit transition text (`from A into B`) instead of the first family mention.
2. The keyword-stuffing feature now treats explicit project-section skill mentions as context in addition to experience-section mentions.

- Transition destination extraction accuracy: 0.0% before → 100.0% after on 151 unique held-out transition resumes.
- Mean contextual-skill omission ratio on 729 held-out resumes with skills and projects: 0.994 before → 0.708 after.

No baseline experiment log was supplied; rerun with `--baseline-log PATH` to add pre-fix model metrics.

## Misclassified and hard cases

The following eight examples are high-confidence errors from the regular test and unseen-family splits. Root-cause categories are evidence-based triage hypotheses, not hidden generator scenario labels. Each proposal includes a measurable validation target.

### 1. `pair_004947` — Alias missed

- Split/family: `test_unseen_family` / design
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.981); score: 55.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 0.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 1.0, 'skill_density': 0.188}`
- Resume snippet: “CAREER OBJECTIVE Design professional with experience in user journey mapping / Adobe XD and Figma. TOOLS AND METHODS user journey mapping &#124; Adobe XD &#124; Figma &#124; motion design &#124; design critique &#124; Adobe Photoshop &#124; typography &#124; interaction design &#124; iconography &#124; color theory &#124; layout”
- JD snippet: “Senior Design Specialist &#124; Senior &#124; design Core requirements (3+ years): visual storytelling; motion design; Adobe Photoshop and brand identity design. Bonus background: layout design and UX research. Education requireme”
- Measurable proposal: Add a regression test for the displayed alias and require 100% extraction of that alias in the fixture before changing the fuzzy threshold.

### 2. `pair_004811` — Label noise

- Split/family: `test_unseen_family` / design
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.993); score: 88.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 2.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.667, 'skill_density': 0.13}`
- Resume snippet: “CAREER OBJECTIVE Design professional with experience in usability testing, service design and user journey mapping. TOOLS AND METHODS usability testing &#124; service design &#124; user journey mapping &#124; accessibility design &#124; animation &#124; typography &#124; user interviews &#124; brand identity desig”
- JD snippet: “Entry Design Specialist Role family: design Seniority: Entry Minimum experience: 7 years. Required skills: typography; animation; interaction design and brand identity design. Preferred skills: user journey mapping and i”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 3. `pair_003407` — Missing info

- Split/family: `test` / finance and accounting
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.945); score: 69.
- Features: `{'mandatory_skill_coverage': 0.5, 'preferred_skill_coverage': 1.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 'unknown', 'experience_missing': 1.0, 'education_match': 1.0, 'education_missing': 1.0, 'keyword_stuffing_indicator': 'unknown', 'skill_density': 0.333}`
- Resume snippet: “PROFESSIONAL SUMMARY Finance And Accounting professional with experience in payroll accounting; AP and tax preparation. TECHNICAL TOOLKIT payroll accounting, AP, tax preparation, internal controls, discounted cash flow, financial analysis, cost accounting, AR, accounting, account”
- JD snippet: “POSITION — Entry Finance And Accounting Specialist Must have • SAP FI • account reconciliation • treasury • GAAP Nice to have: NetSuite and payroll accounting. Experience: 10+ years. Education: no specific degree. Team: ”
- Measurable proposal: Keep this cohort separate and track its macro-F1 plus extraction-missing rate; reject any change that converts unknown evidence into a confirmed mismatch.

### 4. `pair_001212` — Keyword stuffing

- Split/family: `test` / web and frontend
- True label: **Suitable**; prediction: **Partially Suitable** (confidence 0.994); score: 71.
- Features: `{'mandatory_skill_coverage': 0.25, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 2.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.75, 'skill_density': 0.167}`
- Resume snippet: “ABOUT ME Web And Frontend professional with experience in web accessibility, design systems and React. AREAS OF EXPERTISE web accessibility &#124; design systems &#124; React &#124; frontend performance &#124; Cypress &#124; JavaScript &#124; Jest &#124; Playwright &#124; Angular &#124; Storybook &#124; Webpack &#124; Next.js SELECTE”
- JD snippet: “Entry Web And Frontend Specialist Role family: web and frontend Seniority: Entry Minimum experience: 7 years. Required skills: Remix / Svelte / Angular and Redux. Preferred skills: web security and Next.js. Education: no”
- Measurable proposal: Compare error rate for listed skills with and without experience/project mentions; verify the contextual-skill indicator on at least 100 held-out resumes.

### 5. `pair_004416` — Label noise

- Split/family: `test` / sales
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.993); score: 78.
- Features: `{'mandatory_skill_coverage': 0.667, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 8.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.625, 'skill_density': 0.119}`
- Resume snippet: “PROFESSIONAL SUMMARY - Sales professional with experience in account management; lead qualification and inbound sales. TECHNICAL TOOLKIT - account management - lead qualification - inbound sales - MEDDIC - sales operations - customer retention - key account strategy - customer su”
- JD snippet: “We are hiring a Entry Sales Specialist (sales). Candidates should bring at least 1 years of experience and demonstrate sales enablement / sales operations / product demonstrations and MEDDIC. Knowledge of channel sales a”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 6. `pair_003015` — Label noise

- Split/family: `test` / finance and accounting
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.990); score: 94.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 1.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 6.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.786, 'skill_density': 0.192}`
- Resume snippet: “PROFESSIONAL SUMMARY Finance And Accounting professional with experience in budgeting / revenue recognition and AR. TECHNICAL TOOLKIT budgeting &#124; revenue recognition &#124; AR &#124; financial reporting &#124; SAP FI &#124; NetSuite &#124; company valuation &#124; accounts payable &#124; Excel &#124; QuickBooks &#124; treas”
- JD snippet: “Entry Finance And Accounting Specialist Role family: finance and accounting Seniority: Entry Minimum experience: 3 years. Required skills: NetSuite / Excel / budgeting and financial analysis. Preferred skills: QuickBooks”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 7. `pair_004008` — Label noise

- Split/family: `test` / human resources
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.988); score: 87.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': -1.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.667, 'skill_density': 0.132}`
- Resume snippet: “SUMMARY - Human Resources professional with experience in succession planning, organizational development and performance management. SKILLS - succession planning - organizational development - performance management - HRIS - candidate sourcing - applicant tracking systems - Work”
- JD snippet: “POSITION — Entry Human Resources Specialist Must have • background screening • succession planning • leave administration • HRIS Nice to have: conflict resolution and talent acquisition. Experience: 3+ years. Education: ”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 8. `pair_000019` — Label noise

- Split/family: `test` / software development
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.986); score: 75.
- Features: `{'mandatory_skill_coverage': 0.5, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 8.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.75, 'skill_density': 0.171}`
- Resume snippet: “PROFESSIONAL SUMMARY - Software Development professional with experience in Express.js; Django and Scala. TECHNICAL TOOLKIT - Express.js - Django - Scala - distributed systems - GraphQL - API security - integration testing - Python - Spring Boot - Swift - FastAPI - Flask CAREER H”
- JD snippet: “Entry Software Development Specialist Role family: software development Seniority: Entry Minimum experience: 2 years. Required skills: unit testing, Django, Ruby on Rails and Express.js. Preferred skills: Laravel and C#.”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.
