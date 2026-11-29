# Model evaluation

Selected model: **Random Forest**. The report evaluates the regular held-out test set and the separate unseen-family hold-out; neither is used for model selection.

## Held-out evaluation metrics

Raw scores are the unclipped calibrated-probability expectation. Displayed scores are rounded to integers and clipped to the predicted class band (0–44, 45–69, or 70–100).

### Test

- Macro-F1: **0.881**
- Balanced accuracy: **0.884**
- Accuracy: **0.880**
- Raw-score MAE before clipping: **5.33**
- Raw-score Spearman before clipping: **0.896**
- Displayed-score MAE after clipping: **5.32**
- Displayed-score Spearman after clipping: **0.898**
- Score-band disagreement before clipping: **12 / 1200 (1.2%)**
- Score-band disagreement after clipping: **0 / 1200 (0.0%)**
- Multiclass ROC-AUC (OvR macro): **0.941**
- Top-label expected calibration error: **0.037**

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.950     | 0.875  | 0.911 | 328     |
| Partially Suitable | 0.845     | 0.815  | 0.830 | 341     |
| Suitable           | 0.851     | 0.962  | 0.903 | 291     |

Confusion matrix (rows are actual; columns are predicted):

| Actual             | Unsuitable | Partially Suitable | Suitable |
| ------------------ | ---------- | ------------------ | -------- |
| Unsuitable         | 287        | 40                 | 1        |
| Partially Suitable | 15         | 278                | 48       |
| Suitable           | 0          | 11                 | 280      |

### Test Unseen Family

- Macro-F1: **0.880**
- Balanced accuracy: **0.880**
- Accuracy: **0.878**
- Raw-score MAE before clipping: **5.02**
- Raw-score Spearman before clipping: **0.884**
- Displayed-score MAE after clipping: **5.01**
- Displayed-score Spearman after clipping: **0.888**
- Score-band disagreement before clipping: **10 / 1200 (0.8%)**
- Score-band disagreement after clipping: **0 / 1200 (0.0%)**
- Multiclass ROC-AUC (OvR macro): **0.936**
- Top-label expected calibration error: **0.039**

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.949     | 0.816  | 0.877 | 407     |
| Partially Suitable | 0.799     | 0.871  | 0.833 | 419     |
| Suitable           | 0.908     | 0.955  | 0.931 | 374     |

Confusion matrix (rows are actual; columns are predicted):

| Actual             | Unsuitable | Partially Suitable | Suitable |
| ------------------ | ---------- | ------------------ | -------- |
| Unsuitable         | 332        | 75                 | 0        |
| Partially Suitable | 18         | 365                | 36       |
| Suitable           | 0          | 17                 | 357      |

Calibration curves: [evaluation_calibration.png](figures/evaluation_calibration.png)

## Learning curve and over/underfitting

Learning-curve scores use a three-fold GroupKFold on training `jd_id` groups; the feature vectorizer, imputer, and model are refit inside every fold and training size.

| training_rows | train_macro_f1 | train_std | validation_macro_f1 | validation_std |
| ------------- | -------------- | --------- | ------------------- | -------------- |
| 640.000       | 0.917          | 0.008     | 0.878               | 0.002          |
| 1280.000      | 0.916          | 0.001     | 0.890               | 0.011          |
| 1920.000      | 0.919          | 0.000     | 0.895               | 0.009          |
| 2560.000      | 0.921          | 0.004     | 0.897               | 0.011          |

Learning curve: [evaluation_learning_curve.png](figures/evaluation_learning_curve.png)

Train–validation comparison from the five grouped outer folds:

| Model               | Train macro-F1 | Validation macro-F1 | Train minus validation | Validation fold std |
| ------------------- | -------------- | ------------------- | ---------------------- | ------------------- |
| LightGBM            | 0.999          | 0.893               | +0.105                 | 0.019               |
| Logistic Regression | 0.889          | 0.884               | +0.005                 | 0.018               |
| Random Forest       | 0.920          | 0.899               | +0.021                 | 0.018               |
| TF-IDF cosine       | 0.639          | 0.640               | -0.001                 | 0.010               |

A large positive gap suggests overfitting; a near-zero or negative gap can indicate a stable fit or underfitting and must be read with the learning curve.

## Performance by cohort

Cohort macro-F1 uses all three labels, with zero for a class absent from a small cohort. Seniority is parsed only from explicit JD level wording. Resume quality is a visible-text heuristic: missing-info takes precedence when extraction evidence is absent; otherwise buzzwords or a high contextual-skill omission ratio mark noisy resumes.

### Job family and split

| split              | job_family                | n       | macro_f1 | balanced_accuracy |
| ------------------ | ------------------------- | ------- | -------- | ----------------- |
| test               | DevOps and cloud          | 120.000 | 0.942    | 0.946             |
| test               | data and machine learning | 120.000 | 0.884    | 0.885             |
| test               | finance and accounting    | 120.000 | 0.883    | 0.891             |
| test               | human resources           | 120.000 | 0.910    | 0.911             |
| test               | marketing                 | 120.000 | 0.786    | 0.790             |
| test               | sales                     | 120.000 | 0.882    | 0.885             |
| test               | software development      | 120.000 | 0.885    | 0.890             |
| test               | web and frontend          | 120.000 | 0.876    | 0.876             |
| test_unseen_family | design                    | 600.000 | 0.854    | 0.855             |
| test_unseen_family | operations                | 600.000 | 0.906    | 0.906             |

### Seniority

| split              | seniority | n       | macro_f1 | balanced_accuracy |
| ------------------ | --------- | ------- | -------- | ----------------- |
| test               | Entry     | 960.000 | 0.881    | 0.884             |
| test_unseen_family | Associate | 240.000 | 0.868    | 0.869             |
| test_unseen_family | Entry     | 240.000 | 0.877    | 0.881             |
| test_unseen_family | Lead      | 240.000 | 0.881    | 0.880             |
| test_unseen_family | Mid-Level | 240.000 | 0.890    | 0.891             |
| test_unseen_family | Senior    | 240.000 | 0.884    | 0.883             |

### Resume quality

| split              | resume_quality | n       | macro_f1 | balanced_accuracy |
| ------------------ | -------------- | ------- | -------- | ----------------- |
| test               | Clean          | 4.000   | 0.667    | 1.000             |
| test               | Missing-info   | 217.000 | 0.798    | 0.800             |
| test               | Noisy          | 739.000 | 0.906    | 0.908             |
| test_unseen_family | Clean          | 2.000   | 0.222    | 0.500             |
| test_unseen_family | Missing-info   | 254.000 | 0.842    | 0.843             |
| test_unseen_family | Noisy          | 944.000 | 0.892    | 0.891             |

### Held-out unseen families

Overall unseen-family macro-F1: **0.880** on 1200 pairs.

| job_family | n       | macro_f1 | balanced_accuracy |
| ---------- | ------- | -------- | ----------------- |
| design     | 600.000 | 0.854    | 0.855             |
| operations | 600.000 | 0.906    | 0.906             |

## 98% accuracy sanity check

The selected model's measured regular-test accuracy is **0.880**; this is not a 98% claim.
- Label shuffle: grouped validation macro-F1 **0.349 ± 0.040** after shuffling only the training labels.
- Split leakage: random KFold macro-F1 **0.900 ± 0.009** with 100.0% of validation rows sharing a JD with training; GroupKFold macro-F1 **0.899 ± 0.021** with 0.0% JD overlap.
- Trivial majority-class baseline: predicts **Partially Suitable** for every test row; macro-F1 **0.175**, accuracy **0.355**.
The synthetic test set therefore supports neither an unqualified 98% accuracy statement nor random pair-level splitting as an estimate for unseen-JD performance.

## Implemented fixes and before/after measurements

1. Role-family extraction now prefers the destination in explicit transition text (`from A into B`) instead of the first family mention.
2. The keyword-stuffing feature now treats explicit project-section skill mentions as context in addition to experience-section mentions.

- Transition destination extraction accuracy: 0.0% before → 100.0% after on 151 unique held-out transition resumes.
- Mean contextual-skill omission ratio on 729 held-out resumes with skills and projects: 0.994 before → 0.708 after.

Held-out model metrics before the fixes use the preserved v1 training log; after metrics use the retrained model on the same pair IDs.

| Split              | Before macro-F1 | After macro-F1 | Delta macro-F1 | Before balanced accuracy | After balanced accuracy | Before score MAE | After score MAE |
| ------------------ | --------------- | -------------- | -------------- | ------------------------ | ----------------------- | ---------------- | --------------- |
| test               | 0.902           | 0.881          | -0.021         | 0.904                    | 0.884                   | 5.37             | 5.33            |
| test_unseen_family | 0.894           | 0.880          | -0.014         | 0.895                    | 0.880                   | 4.99             | 5.02            |

## Misclassified and hard cases

The following eight examples are high-confidence errors from the regular test and unseen-family splits. Root-cause categories are evidence-based triage hypotheses, not hidden generator scenario labels. Each proposal includes a measurable validation target.

### 1. `pair_004947` — Alias missed

- Split/family: `test_unseen_family` / design
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.994); score: 55.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 0.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 1.0, 'skill_density': 0.188}`
- Resume snippet: “CAREER OBJECTIVE Design professional with experience in user journey mapping / Adobe XD and Figma. TOOLS AND METHODS user journey mapping &#124; Adobe XD &#124; Figma &#124; motion design &#124; design critique &#124; Adobe Photoshop &#124; typography &#124; interaction design &#124; iconography &#124; color theory &#124; layout”
- JD snippet: “Senior Design Specialist &#124; Senior &#124; design Core requirements (3+ years): visual storytelling; motion design; Adobe Photoshop and brand identity design. Bonus background: layout design and UX research. Education requireme”
- Measurable proposal: Add a regression test for the displayed alias and require 100% extraction of that alias in the fixture before changing the fuzzy threshold.

### 2. `pair_000607` — Label noise

- Split/family: `test` / data and machine learning
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.995); score: 77.
- Features: `{'mandatory_skill_coverage': 0.5, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 0.5, 'experience_gap': 10.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.727, 'skill_density': 0.186}`
- Resume snippet: “PROFILE Transitioning from data and machine learning into marketing; transferable experience includes Meta Ads, ML, PyTorch, probability, statistics, neural networks, scikit-learn, expe. CORE SKILLS Meta Ads, ML, PyTorch, probability, statistics, neural networks, scikit-learn, ex”
- JD snippet: “Entry Data And Machine Learning Specialist Role family: data and machine learning Seniority: Entry Minimum experience: 5 years. Required skills: experiment design; XGBoost; machine learning and data warehousing. Preferre”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 3. `pair_002039` — Missing info

- Split/family: `test` / DevOps and cloud
- True label: **Partially Suitable**; prediction: **Unsuitable** (confidence 0.975); score: 55.
- Features: `{'mandatory_skill_coverage': 0.0, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 0.0, 'experience_gap': 8.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 1.0, 'keyword_stuffing_indicator': 0.5, 'skill_density': 0.095}`
- Resume snippet: “TECHNICAL TOOLKIT C#, design patterns CAREER HISTORY Experience: 9 years across software development roles. Selected work: delivered improvements using design patterns.”
- JD snippet: “We are hiring a Entry Devops And Cloud Specialist (DevOps and cloud). Candidates should bring at least 1 years of experience and demonstrate GitHub Actions; Grafana; observability and incident response. Knowledge of Open”
- Measurable proposal: Keep this cohort separate and track its macro-F1 plus extraction-missing rate; reject any change that converts unknown evidence into a confirmed mismatch.

### 4. `pair_000639` — Keyword stuffing

- Split/family: `test` / data and machine learning
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.995); score: 69.
- Features: `{'mandatory_skill_coverage': 0.5, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 3.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.786, 'skill_density': 0.179}`
- Resume snippet: “PROFILE Data And Machine Learning professional with experience in data visualization / computer vision and natural language processing. CORE SKILLS data visualization &#124; computer vision &#124; natural language processing &#124; Apache Spark &#124; scikit-learn &#124; recommender systems &#124; model evalu”
- JD snippet: “Entry Data And Machine Learning Specialist Role family: data and machine learning Seniority: Entry Minimum experience: 5 years. Required skills: experiment design; XGBoost; machine learning and data warehousing. Preferre”
- Measurable proposal: Compare error rate for listed skills with and without experience/project mentions; verify the contextual-skill indicator on at least 100 held-out resumes.

### 5. `pair_001207` — Label noise

- Split/family: `test` / web and frontend
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.992); score: 71.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 1.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 5.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 1.0, 'skill_density': 0.207}`
- Resume snippet: “PROFESSIONAL SUMMARY - Web And Frontend professional with experience in Angular, JS and responsive design. TECHNICAL TOOLKIT - Angular - JS - responsive design - Next.js - design systems - web security - Storybook - Remix - Sass - Webpack - Cypress - Zustand - CSS - progressive w”
- JD snippet: “Entry Web And Frontend Specialist Role family: web and frontend Seniority: Entry Minimum experience: 7 years. Required skills: Remix / Svelte / Angular and Redux. Preferred skills: web security and Next.js. Education: no”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 6. `pair_001621` — Label noise

- Split/family: `test` / web and frontend
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.990); score: 71.
- Features: `{'mandatory_skill_coverage': 0.5, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 7.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.75, 'skill_density': 0.188}`
- Resume snippet: “PROFESSIONAL SUMMARY Transitioning from software development into web and frontend; transferable experience includes unit testing, GraphQL, .NET, Flask, distributed systems, Python, Swift, Zustand, R. TECHNICAL TOOLKIT unit testing, GraphQL, .NET, Flask, distributed systems, Pyth”
- JD snippet: “POSITION — Entry Web And Frontend Specialist Must have • Zustand • Redux • React • Sass Nice to have: browser APIs and Angular. Experience: 2+ years. Education: no specific degree. Team: web and frontend; level: Entry.”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 7. `pair_000019` — Label noise

- Split/family: `test` / software development
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.990); score: 75.
- Features: `{'mandatory_skill_coverage': 0.5, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 8.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.75, 'skill_density': 0.171}`
- Resume snippet: “PROFESSIONAL SUMMARY - Software Development professional with experience in Express.js; Django and Scala. TECHNICAL TOOLKIT - Express.js - Django - Scala - distributed systems - GraphQL - API security - integration testing - Python - Spring Boot - Swift - FastAPI - Flask CAREER H”
- JD snippet: “Entry Software Development Specialist Role family: software development Seniority: Entry Minimum experience: 2 years. Required skills: unit testing, Django, Ruby on Rails and Express.js. Preferred skills: Laravel and C#.”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 8. `pair_005084` — Alias missed

- Split/family: `test_unseen_family` / design
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.989); score: 70.
- Features: `{'mandatory_skill_coverage': 0.667, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 2.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 1.0, 'skill_density': 0.175}`
- Resume snippet: “CAREER OBJECTIVE - Design professional with experience in motion design; UX research and prototyping. TOOLS AND METHODS - motion design - UX research - prototyping - typography - usability evaluation - user journey mapping - Figma - user interviews - animation - visual storytelli”
- JD snippet: “Mid-level Design Specialist &#124; Mid-level &#124; design Core requirements (2+ years): prototyping; user interviews; Adobe Illustrator and color theory. Bonus background: Adobe InDesign and information architecture. Education re”
- Measurable proposal: Add a regression test for the displayed alias and require 100% extraction of that alias in the fixture before changing the fuzzy threshold.
