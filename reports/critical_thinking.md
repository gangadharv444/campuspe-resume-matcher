# Critical thinking and evidence

This review uses the completed synthetic-data runs documented in the
[evaluation report](evaluation.md), [sanity checks](sanity_checks.md),
[model comparison](model_comparison.md), [EDA findings](eda_findings.md),
[feature reference](feature_list.md), and
[dataset documentation](../data/README.md). Metrics below describe agreement
with generated labels only; they are not evidence of hiring validity.

## 1. Does this project support a 98% accuracy claim?

No. The selected Random Forest measured **0.880 accuracy** and **0.881
macro-F1** on the regular held-out test set. On the separate held-out families,
it measured **0.878 accuracy** and **0.880 macro-F1**. Neither split reached
98%, and both are synthetic.

The label-shuffle test returned grouped-validation macro-F1 of **0.349 ±
0.040**, near the three-class chance level. A majority-class baseline scored
**0.355 accuracy** and **0.175 macro-F1**. Random KFold scored **0.900 ±
0.009** macro-F1 versus **0.899 ± 0.021** for GroupKFold, a small mean
difference of **0.001**; however, **100%** of random-fold validation rows
shared a job description with training, compared with **0%** under GroupKFold.
The overlap makes random pair-level CV unsuitable for estimating performance
on unseen postings even though its measured score gap is small.

Evidence: [evaluation](evaluation.md#98-accuracy-sanity-check) and
[sanity checks](sanity_checks.md#1-label-shuffle).

## 2. What did error analysis reveal, and what was fixed?

The evaluation report prints eight high-confidence errors. Its categories are
transparent triage hypotheses, not generator-provided ground truth. Most
examples are classified as likely label noise because the recorded class can
disagree with the noisy numeric score. For example, `pair_004811` has score
**88** and a **0.993** confidence prediction of Suitable, while its recorded
label is Partially Suitable. The report also identifies a missing-information
case (`pair_002039`) and a keyword-stuffing case (`pair_001212`), illustrating
that extraction uncertainty and listed-but-unsupported skills need separate
diagnosis.

Two parser/feature defects were corrected without adding rows:

- Transition resumes now prefer the destination family. Accuracy on the **151**
  held-out transition resumes changed from **0.0%** to **100.0%**.
- The contextual-skill feature now counts skills evidenced in projects as
  well as experience. Its mean omission ratio on **729** held-out resumes
  with skills and projects changed from **0.994** to **0.708**.

The preserved v1 training log recorded macro-F1 of **0.902** on test and
**0.894** on unseen families; the retrained model measured **0.881** and
**0.880**, respectively, on the same pair IDs. The code-level extraction
checks improved, but end-to-end model metrics did not; the fixes were informed
by held-out errors, so a newly locked dataset is needed for an unbiased
post-fix estimate.

Evidence: [implemented fixes and error cases](evaluation.md#implemented-fixes-and-beforeafter-measurements).

## 3. How can the model improve without collecting more data?

First address known defects in extraction, feature semantics, and evaluation
protocol before changing model complexity. The fixes improved targeted
extraction checks, though the retrained hold-out macro-F1 was lower than v1.
The ablation study also shows which
existing signals carry information: removing `role_and_title` reduced
grouped-CV macro-F1 by **0.155**, while removing `skill_matching` reduced it
by **0.038**, `education` by **0.016**, and `experience` by **0.016**. These
results support preserving useful features while improving their accuracy and
missing-value handling.

Model choice matters as well. Random Forest reached grouped-CV macro-F1
**0.899** with a train-validation gap of **0.021**; LightGBM reached **0.893**
with a gap of **0.105**. The latter gap is a stronger overfitting signal in
these runs, so further LightGBM tuning should prioritize regularization and
shallower fits rather than more complexity. Keep all selection inside
job-description-grouped folds, and use new data only after these changes are
locked.

Evidence: [ablation and train-validation results](model_comparison.md).

## 4. How should unseen skills be handled?

The current extraction path canonicalizes known aliases and spelling variants
with the curated taxonomy and fuzzy matching. A curated related-skill group
can contribute **0.5** soft coverage, while an exact skill contributes **1**;
this is a heuristic, not proof that two skills are interchangeable. If the
resume contains no recognized skill evidence, mandatory skills are reported
as unverified rather than confirmed absent. Unsupported job-description
skills produce a warning instead of being silently treated as a mismatch.

The feature builder also supports full-text and skills-to-requirements
sentence-embedding similarities. However, the current training protocol
explicitly excludes embeddings, so they do **not** contribute to the selected
model's predictions. The reported **0.880** unseen-family macro-F1 measures
generalization to held-out job families, not generalization to unseen skill
vocabulary. Treat embeddings as a candidate extension: cache the local model,
then compare it with the current model using job-grouped validation and a
separate held-out set of genuinely novel skill terms before claiming benefit.

Evidence: [feature definitions](feature_list.md), [training protocol](model_comparison.md#protocol),
and [unseen-family results](evaluation.md#held-out-unseen-families).

## 5. What should be monitored, and how should feedback be used?

No production drift or feedback measurements exist in these reports. A
deployment should establish a training-reference distribution and monitor
feature and cohort drift with PSI, including skill-extraction coverage,
missing-information rates, family mix, and score distributions. Alert limits
should be selected from validated reference windows; no PSI threshold is
claimed here.

Track confidence and calibration alongside drift. The persisted model uses a
**0.55** low-confidence cutoff. The evaluation measured uncertain rates of
**0.009** on test and **0.008** on unseen families; expected calibration error
was **0.037** and **0.039**, respectively, while Brier scores were **0.199**
and **0.212**. These are offline baselines, not production service-level
targets. Log model version, input-quality warnings, confidence, predicted
class, and human-reviewed outcome so calibration can be checked by cohort.

For a feedback loop, have reviewers adjudicate errors and score/class
disagreements, retain only appropriately consented and minimized data, and
version the reviewed labels. Retrain only after review, then repeat
job-description-grouped validation, calibration checks, and error analysis.
Never use an unreviewed prediction as its own training label.

Evidence: [model comparison](model_comparison.md#hold-out-results) and
[evaluation](evaluation.md#98-accuracy-sanity-check).

## 6. What are the three most important limitations, and how can they be mitigated?

| Limitation | Evidence from these runs | Mitigation |
| --- | --- | --- |
| Synthetic-only data cannot establish real hiring validity or fairness. | The reported hold-outs and labels are generated; the project has no real applicant or employment-outcome evaluation. | Before any real use, obtain appropriately governed, representative, human-reviewed evaluation data and independently assess subgroup performance and validity. |
| The model depends heavily on role-family signals and performance varies across held-out families. | `role_family_similarity` has permutation importance **0.1979**. Held-out macro-F1 is **0.854** for design and **0.906** for operations. | Test additional unseen families and employers; audit family-specific errors; avoid treating family similarity as a substitute for demonstrated skills. |
| Labels and extraction are imperfect, especially for unsupported terminology and small quality cohorts. | The generator reports **5.63%** intentional label noise; EDA found **728** score/class disagreements (**12.1%**). The evaluation's Clean cohort contains only **4** test and **2** unseen-family examples. | Review ambiguous labels, preserve unknown-versus-mismatch behavior, expand and validate the taxonomy, and avoid drawing conclusions from tiny cohorts. Evaluate embeddings and novel-skill cases separately before adoption. |

These mitigations are proposals, not measured outcomes. The full metrics,
cohort tables, and error examples remain in the
[evaluation report](evaluation.md).
