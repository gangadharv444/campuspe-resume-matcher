# Synthetic resume–job matching dataset

## Sources

All records are generated locally by `src/generate_data.py`; there are no external
resume, job-posting, or personal-data sources and no paid or generative API calls.
The default seed is `42`. Run `make data` (or
`python -m src.generate_data --help`) to regenerate the corpus. The default run
creates 150 job descriptions, 1,500 resumes, and 6,000 labeled pairs under
`data/`.

## Label logic

The labeler uses hidden profile attributes rather than resume text. In particular,
keyword-stuffed claims are not treated as verified capability. For each
resume–job pair it combines:

* mandatory-skill coverage (42%): fraction of required canonical skills in the
  profile's latent skill set;
* experience fit (23%): full credit at or above the minimum, a graduated score
  below it, and neutral-but-not-perfect credit when years are unstated;
* qualification match (15%): full credit when the stated degree meets the
  requirement, partial credit for an explicit shortfall, and non-zero credit
  when qualification information is missing;
* domain relevance (20%): strongest for same-family experience, intermediate
  for related families or career switches, and lower for unrelated backgrounds.

Latent scores at or above 0.70 map to **Suitable**, scores from 0.45 through
0.69 map to **Partially Suitable**, and lower scores map to **Unsuitable**. A
6% random adjacent-class perturbation models annotation noise; the 0–100
`score` is the latent composite with bounded numerical noise, so a noisy class
can occasionally disagree with its score. Pair sampling is stratified by latent
score class to reduce the strong class skew observed in an initial unstratified
run. These are synthetic targets for experimentation, not employment decisions.

Each job description has varied free-text formatting and records its role
family, seniority, minimum years, degree requirement, four mandatory skills,
and two preferred skills. Resume files use multiple heading styles, prose and
bullet layouts, aliases, typos, irrelevant skills, missing sections, and
variable experience and education details. The scenario mix includes career
switchers, keyword stuffers, synonym/alias users, overqualified and sparse
profiles, and profiles with missing information.

## Splits and leakage controls

`pairs.csv` contains `job_family`, `pair_id`, `jd_id`, `resume_id`, `label`,
`score`, and `split`. Design and operations are reserved entirely as
`test_unseen_family` for family-generalization experiments. For other families,
whole job descriptions are assigned to `test` or `train` using a separate
`Random(seed + 1)` stream. Per-family test selection balances seniority without
changing the main generation RNG or the generated text, labels, or scores. A
`jd_id` never appears in more than one split. The hidden scoring attributes are
not exported as pair columns. Feature preprocessing and vectorizer fitting must
still happen inside each training fold, and experiments should group by `jd_id`.

## Assumptions and limitations

* The skill lists, aliases, job requirements, and career-family relationships
  are hand-curated simplifications. Real job titles and skill language are much
  less standardized.
* Synthetic profiles do not capture real career histories, employment gaps,
  portfolios, certifications, non-English resumes, or regional qualification
  equivalencies.
* The scoring weights and cutoffs are illustrative assumptions, not validated
  hiring criteria. Labels do not measure job performance or candidate potential.
* The data contains no intentionally generated protected traits, but synthetic
  education, experience, and family assumptions can still encode simplistic
  proxies or distortions. Do not use the corpus to screen real people.
* Resume and job documents are synthetic and do not represent real applicants
  or vacancies.

## Data-quality checks and known issues

Generation writes stable IDs and checks that every `(jd_id, resume_id)` pair is
unique. Pair IDs are assigned once per row; the same resume may legitimately be
paired with multiple distinct jobs. The default unstratified experiment
produced 850 Suitable, 2,468 Partially Suitable, and 2,682 Unsuitable pairs;
latent-score stratification was added to correct that imbalance. Class labels
are still perturbed intentionally. The regenerated default seed-42 corpus has
1,872 Suitable, 2,088 Partially Suitable, and 2,040 Unsuitable pairs; 338 of
6,000 labels (5.63%) were perturbed. The duplicate `(jd_id, resume_id)` check
found zero duplicates. The seed-42 split contains 3,840 train, 960 grouped
test, and 1,200 unseen-family test pairs. These counts come from a completed
default generator run; reruns with another seed can differ. The generator
reports pair counts, class counts, duplicate-pair count, and label-noise rate
on every run.

The regenerated seed-42 seniority counts are by job description (not pair):

| Split | Entry | Associate | Mid-level | Senior | Lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 19 | 19 | 20 | 19 | 19 |
| test | 5 | 5 | 4 | 5 | 5 |
| test_unseen_family | 6 | 6 | 6 | 6 | 6 |

This removes the prior confound where every regular test posting was Entry and
none of the Entry postings appeared in training.

Visible resume text can contain irrelevant or inflated skill mentions by design;
these are hard negatives and a source of realistic label ambiguity. The latent
skill set is deliberately not exported, avoiding a direct target leak, but the
fixed generation templates, family vocabulary, and file IDs can still make
synthetic artifacts easier to learn than real documents. Do not treat random
pair-level splitting as valid evaluation; use the provided job-group splits.
