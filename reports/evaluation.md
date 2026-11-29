# Model evaluation

Selected model: **LightGBM**. The report evaluates the regular held-out test set and the separate unseen-family hold-out; neither is used for model selection.

## Held-out evaluation metrics

Raw scores are the unclipped calibrated-probability expectation. Displayed scores are rounded to integers and clipped to the predicted class band (0–44, 45–69, or 70–100).

### Test

- Macro-F1: **0.911**
- Balanced accuracy: **0.912**
- Accuracy: **0.910**
- Raw-score MAE before clipping: **5.01**
- Raw-score Spearman before clipping: **0.901**
- Displayed-score MAE after clipping: **4.98**
- Displayed-score Spearman after clipping: **0.903**
- Score-band disagreement before clipping: **8 / 960 (0.8%)**
- Score-band disagreement after clipping: **0 / 960 (0.0%)**
- Multiclass ROC-AUC (OvR macro): **0.958**
- Top-label expected calibration error: **0.015**

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.968     | 0.909  | 0.938 | 331     |
| Partially Suitable | 0.869     | 0.869  | 0.869 | 327     |
| Suitable           | 0.898     | 0.957  | 0.926 | 302     |

Confusion matrix (rows are actual; columns are predicted):

| Actual             | Unsuitable | Partially Suitable | Suitable |
| ------------------ | ---------- | ------------------ | -------- |
| Unsuitable         | 301        | 30                 | 0        |
| Partially Suitable | 10         | 284                | 33       |
| Suitable           | 0          | 13                 | 289      |

### Test Unseen Family

- Macro-F1: **0.884**
- Balanced accuracy: **0.884**
- Accuracy: **0.882**
- Raw-score MAE before clipping: **5.05**
- Raw-score Spearman before clipping: **0.882**
- Displayed-score MAE after clipping: **5.03**
- Displayed-score Spearman after clipping: **0.888**
- Score-band disagreement before clipping: **13 / 1200 (1.1%)**
- Score-band disagreement after clipping: **0 / 1200 (0.0%)**
- Multiclass ROC-AUC (OvR macro): **0.939**
- Top-label expected calibration error: **0.034**

| Class              | Precision | Recall | F1    | Support |
| ------------------ | --------- | ------ | ----- | ------- |
| Unsuitable         | 0.947     | 0.830  | 0.885 | 407     |
| Partially Suitable | 0.806     | 0.871  | 0.837 | 419     |
| Suitable           | 0.910     | 0.949  | 0.929 | 374     |

Confusion matrix (rows are actual; columns are predicted):

| Actual             | Unsuitable | Partially Suitable | Suitable |
| ------------------ | ---------- | ------------------ | -------- |
| Unsuitable         | 338        | 69                 | 0        |
| Partially Suitable | 19         | 365                | 35       |
| Suitable           | 0          | 19                 | 355      |

Calibration curves: [evaluation_calibration.png](figures/evaluation_calibration.png)

## Learning curve and over/underfitting

Learning-curve scores use a three-fold GroupKFold on training `jd_id` groups; the feature vectorizer, imputer, and model are refit inside every fold and training size.

| training_rows | train_macro_f1 | train_std | validation_macro_f1 | validation_std |
| ------------- | -------------- | --------- | ------------------- | -------------- |
| 640.000       | 0.997          | 0.003     | 0.854               | 0.022          |
| 1280.000      | 0.958          | 0.009     | 0.877               | 0.015          |
| 1920.000      | 0.932          | 0.005     | 0.894               | 0.016          |
| 2560.000      | 0.932          | 0.008     | 0.899               | 0.018          |

Learning curve: [evaluation_learning_curve.png](figures/evaluation_learning_curve.png)

Train–validation comparison from the five grouped outer folds:

| Model               | Train macro-F1 | Validation macro-F1 | Train minus validation | Validation fold std |
| ------------------- | -------------- | ------------------- | ---------------------- | ------------------- |
| LightGBM            | 0.916          | 0.899               | +0.017                 | 0.011               |
| Logistic Regression | 0.886          | 0.877               | +0.009                 | 0.010               |
| Random Forest       | 0.934          | 0.892               | +0.042                 | 0.006               |
| TF-IDF cosine       | 0.631          | 0.630               | +0.001                 | 0.036               |

A large positive gap suggests overfitting; a near-zero or negative gap can indicate a stable fit or underfitting and must be read with the learning curve.

## Performance by cohort

Cohort macro-F1 uses all three labels, with zero for a class absent from a small cohort. Seniority is parsed only from explicit JD level wording. Resume quality is a visible-text heuristic: missing-info takes precedence when extraction evidence is absent; otherwise buzzwords or a high contextual-skill omission ratio mark noisy resumes.

### Job family and split

| split              | job_family                | n       | macro_f1 | balanced_accuracy |
| ------------------ | ------------------------- | ------- | -------- | ----------------- |
| test               | DevOps and cloud          | 120.000 | 0.934    | 0.937             |
| test               | data and machine learning | 120.000 | 0.878    | 0.881             |
| test               | finance and accounting    | 120.000 | 0.899    | 0.900             |
| test               | human resources           | 120.000 | 0.942    | 0.942             |
| test               | marketing                 | 120.000 | 0.926    | 0.928             |
| test               | sales                     | 120.000 | 0.899    | 0.901             |
| test               | software development      | 120.000 | 0.941    | 0.942             |
| test               | web and frontend          | 120.000 | 0.868    | 0.869             |
| test_unseen_family | design                    | 600.000 | 0.851    | 0.852             |
| test_unseen_family | operations                | 600.000 | 0.916    | 0.916             |

### Seniority

| split              | seniority | n       | macro_f1 | balanced_accuracy |
| ------------------ | --------- | ------- | -------- | ----------------- |
| test               | Associate | 200.000 | 0.899    | 0.900             |
| test               | Entry     | 200.000 | 0.882    | 0.884             |
| test               | Lead      | 200.000 | 0.940    | 0.941             |
| test               | Mid-Level | 160.000 | 0.906    | 0.909             |
| test               | Senior    | 200.000 | 0.926    | 0.927             |
| test_unseen_family | Associate | 240.000 | 0.877    | 0.877             |
| test_unseen_family | Entry     | 240.000 | 0.886    | 0.889             |
| test_unseen_family | Lead      | 240.000 | 0.877    | 0.876             |
| test_unseen_family | Mid-Level | 240.000 | 0.890    | 0.891             |
| test_unseen_family | Senior    | 240.000 | 0.889    | 0.888             |

### Resume quality

| split              | resume_quality | n       | macro_f1 | balanced_accuracy |
| ------------------ | -------------- | ------- | -------- | ----------------- |
| test               | Clean          | 3.000   | 0.667    | 1.000             |
| test               | Missing-info   | 197.000 | 0.874    | 0.876             |
| test               | Noisy          | 760.000 | 0.920    | 0.921             |
| test_unseen_family | Clean          | 2.000   | 0.222    | 0.500             |
| test_unseen_family | Missing-info   | 254.000 | 0.859    | 0.860             |
| test_unseen_family | Noisy          | 944.000 | 0.891    | 0.890             |

### Held-out unseen families

Overall unseen-family macro-F1: **0.884** on 1200 pairs.

| job_family | n       | macro_f1 | balanced_accuracy |
| ---------- | ------- | -------- | ----------------- |
| design     | 600.000 | 0.851    | 0.852             |
| operations | 600.000 | 0.916    | 0.916             |

## 98% accuracy sanity check

The selected model's measured regular-test accuracy is **0.910**; this is not a 98% claim.
- Label shuffle: grouped validation macro-F1 **0.327 ± 0.020** after shuffling only the training labels.
- Split leakage: random KFold macro-F1 **0.901 ± 0.006** with 100.0% of validation rows sharing a JD with training; GroupKFold macro-F1 **0.900 ± 0.013** with 0.0% JD overlap.
- Trivial majority-class baseline: predicts **Partially Suitable** for every test row; macro-F1 **0.169**, accuracy **0.341**.
The synthetic test set therefore supports neither an unqualified 98% accuracy statement nor random pair-level splitting as an estimate for unseen-JD performance.

## Fix diagnostics and archived v1 versus v2

1. Role-family extraction now prefers the destination in explicit transition text (`from A into B`) instead of the first family mention.
2. The keyword-stuffing feature now treats explicit project-section skill mentions as context in addition to experience-section mentions.

- Transition destination extraction accuracy: 0.0% before → 100.0% after on 155 unique held-out transition resumes.
- Mean contextual-skill omission ratio on 742 held-out resumes with skills and projects: 0.993 before → 0.707 after.

The archived v1 metrics are from `reports/archive_v1/experiment_log.csv`; current metrics are from the retrained v2 model. The regular test split changed with seniority balancing, so these versions are not directly comparable; the unseen-family hold-out remains family-disjoint.

| Split              | v1 macro-F1 | v2 macro-F1 | v2 minus v1 macro-F1 | v1 balanced accuracy | v2 balanced accuracy | v1 score MAE | v2 score MAE |
| ------------------ | ----------- | ----------- | -------------------- | -------------------- | -------------------- | ------------ | ------------ |
| test               | 0.895       | 0.911       | +0.016               | 0.897                | 0.912                | 5.71         | 5.01         |
| test_unseen_family | 0.889       | 0.884       | -0.006               | 0.890                | 0.884                | 5.33         | 5.05         |

## Misclassified and hard cases

The following eight examples are high-confidence errors from the regular test and unseen-family splits. Root-cause categories are evidence-based triage hypotheses, not hidden generator scenario labels. Each proposal includes a measurable validation target.

### 1. `pair_004819` — Alias missed

- Split/family: `test_unseen_family` / design
- True label: **Unsuitable**; prediction: **Partially Suitable** (confidence 0.994); score: 41.
- Features: `{'mandatory_skill_coverage': 0.25, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': -7.0, 'experience_missing': 0.0, 'education_match': 0.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.75, 'skill_density': 0.194}`
- Resume snippet: “PROFILE Design professional with experience in visual storytelling, UI design and accessibility design. CORE SKILLS visual storytelling, UI design, accessibility design, service design, Sketch, user flows, Adobe XD, brand identity design, layout design, content design, iconograph”
- JD snippet: “Entry Design Specialist Role family: design Seniority: Entry Minimum experience: 7 years. Required skills: typography; animation; interaction design and brand identity design. Preferred skills: user journey mapping and i”
- Measurable proposal: Add a regression test for the displayed alias and require 100% extraction of that alias in the fixture before changing the fuzzy threshold.

### 2. `pair_004234` — Label noise

- Split/family: `test` / sales
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.982); score: 85.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 'unknown', 'experience_missing': 1.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 'unknown', 'skill_density': 0.229}`
- Resume snippet: “CAREER OBJECTIVE Sales professional with experience in contract management; account management and pipeline management. TOOLS AND METHODS contract management, account management, pipeline management, cross-selling, customer retention, lead qualification, upselling, quota attainme”
- JD snippet: “Entry Sales Specialist Role family: sales Seniority: Entry Minimum experience: 3 years. Required skills: cross-selling / contract management / CRM and customer retention. Preferred skills: lead qualification and customer”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 3. `pair_005881` — Missing info

- Split/family: `test_unseen_family` / operations
- True label: **Unsuitable**; prediction: **Partially Suitable** (confidence 0.985); score: 42.
- Features: `{'mandatory_skill_coverage': 0.0, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 8.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 1.0, 'keyword_stuffing_indicator': 0.5, 'skill_density': 0.105}`
- Resume snippet: “SKILLS relationship building, revenue operations EMPLOYMENT Experience: 10 years across sales roles. Selected work: delivered improvements using revenue operations.”
- JD snippet: “Mid-level Operations Specialist Role family: operations Seniority: Mid-level Minimum experience: 2 years. Required skills: root cause analysis; supply chain management; demand planning and compliance management. Preferre”
- Measurable proposal: Keep this cohort separate and track its macro-F1 plus extraction-missing rate; reject any change that converts unknown evidence into a confirmed mismatch.

### 4. `pair_005526` — Keyword stuffing

- Split/family: `test_unseen_family` / operations
- True label: **Unsuitable**; prediction: **Partially Suitable** (confidence 0.986); score: 44.
- Features: `{'mandatory_skill_coverage': 0.0, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 0.5, 'experience_gap': -1.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.769, 'skill_density': 0.154}`
- Resume snippet: “CAREER OBJECTIVE Transitioning from operations into finance and accounting; transferable experience includes operational reporting &#124; inventory management &#124; demand planning &#124; tax preparation &#124; custome. TOOLS AND METHODS operational reporting &#124; inventory management &#124; demand plannin”
- JD snippet: “Senior Operations Specialist &#124; Senior &#124; operations Core requirements (1+ years): business continuity / quality management / process improvement and project management. Bonus background: process mapping and risk assessmen”
- Measurable proposal: Compare error rate for listed skills with and without experience/project mentions; verify the contextual-skill indicator on at least 100 held-out resumes.

### 5. `pair_005210` — Keyword stuffing

- Split/family: `test_unseen_family` / design
- True label: **Unsuitable**; prediction: **Partially Suitable** (confidence 0.985); score: 42.
- Features: `{'mandatory_skill_coverage': 0.0, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 5.0, 'experience_missing': 0.0, 'education_match': 0.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.7, 'skill_density': 0.125}`
- Resume snippet: “PROFESSIONAL SUMMARY Transitioning from marketing into design; transferable experience includes search engine optimization &#124; copywriting &#124; content marketing &#124; demand generation &#124; marketi. TECHNICAL TOOLKIT search engine optimization &#124; copywriting &#124; content marketing &#124; demand gene”
- JD snippet: “POSITION — Entry Design Specialist Must have • Adobe Photoshop • Sketch • Adobe Illustrator • iconography Nice to have: user journey mapping and accessibility design. Experience: 3+ years. Education: bachelor's degree. T”
- Measurable proposal: Compare error rate for listed skills with and without experience/project mentions; verify the contextual-skill indicator on at least 100 held-out resumes.

### 6. `pair_004811` — Label noise

- Split/family: `test_unseen_family` / design
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.982); score: 88.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.5, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 2.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.667, 'skill_density': 0.13}`
- Resume snippet: “CAREER OBJECTIVE Design professional with experience in usability testing, service design and user journey mapping. TOOLS AND METHODS usability testing &#124; service design &#124; user journey mapping &#124; accessibility design &#124; animation &#124; typography &#124; user interviews &#124; brand identity desig”
- JD snippet: “Entry Design Specialist Role family: design Seniority: Entry Minimum experience: 7 years. Required skills: typography; animation; interaction design and brand identity design. Preferred skills: user journey mapping and i”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 7. `pair_000499` — Label noise

- Split/family: `test` / software development
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.975); score: 100.
- Features: `{'mandatory_skill_coverage': 1.0, 'preferred_skill_coverage': 1.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': 3.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 1.0, 'skill_density': 0.222}`
- Resume snippet: “PROFESSIONAL SUMMARY Software Development professional with experience in Ruby on Rails, Django and Spring Boot. TECHNICAL TOOLKIT Ruby on Rails &#124; Django &#124; Spring Boot &#124; unit testing &#124; Ruby &#124; GraphQL &#124; Laravel &#124; C# &#124; C++ &#124; Python &#124; Express.js &#124; Scala &#124; API security &#124; microservice”
- JD snippet: “Mid-level Software Development Specialist Role family: software development Seniority: Mid-level Minimum experience: 0 years. Required skills: Ruby on Rails / C# / Express.js and API security. Preferred skills: C++ and S”
- Measurable proposal: Audit the score/class disagreement cohort and report its macro-F1 separately; do not overwrite labels from the noisy score without reviewing the documented perturbation.

### 8. `pair_005288` — Alias missed

- Split/family: `test_unseen_family` / design
- True label: **Partially Suitable**; prediction: **Suitable** (confidence 0.972); score: 78.
- Features: `{'mandatory_skill_coverage': 0.75, 'preferred_skill_coverage': 0.0, 'resume_skills_missing': 0.0, 'role_family_similarity': 1.0, 'experience_gap': -6.0, 'experience_missing': 0.0, 'education_match': 1.0, 'education_missing': 0.0, 'keyword_stuffing_indicator': 0.667, 'skill_density': 0.158}`
- Resume snippet: “CAREER OBJECTIVE Design professional with experience in interaction design; wireframing and motion design. TOOLS AND METHODS interaction design, wireframing, motion design, information architecture, UI design, Adobe InDesign, color theory, content design, visual storytelling PROJ”
- JD snippet: “Mid-level Design Specialist Role family: design Seniority: Mid-level Minimum experience: 10 years. Required skills: visual storytelling, Adobe XD, UI design and interaction design. Preferred skills: layout design and bra”
- Measurable proposal: Add a regression test for the displayed alias and require 100% extraction of that alias in the fixture before changing the fuzzy threshold.
