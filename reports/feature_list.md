# Pair feature reference

`PairFeatureBuilder` accepts rows containing `resume_text` and `jd_text`.
`load_pair_texts(pairs, data_dir)` joins the generated ID columns to the
individual source files. Fit the builder on only the current training fold,
then call `transform` for validation or test rows. The TF-IDF vocabulary is
created in `fit`; `transform` never updates it. Sentence embeddings use the
cached `sentence-transformers/all-MiniLM-L6-v2` model and cached vectors for
repeated texts. `include_embeddings=False` omits both embedding columns for
deliberately non-embedding experiments. When no structured JD criteria are
extractable, the skills-to-requirements embedding uses the full JD text.

NaN values mean that the comparison is undefined because one side was not
stated or could not be extracted. The paired `*_missing` / `*_not_stated`
columns identify these cases; missing information is not converted into a
zero match. An explicit, stated requirement with a known resume value can
produce a zero match.

## Features

| Group | Column | Meaning and justification |
|---|---|---|
| Input quality | `resume_text_missing`, `jd_text_missing` | The source document is absent or blank; lets downstream models distinguish empty inputs from poor matches. |
| Mandatory skills | `mandatory_skill_coverage` | Fraction of stated mandatory taxonomy skills found in the resume. NaN when either side is not stated. |
| Mandatory skills | `matched_mandatory_skill_count`, `missing_mandatory_skill_count` | Raw counts of confirmed matches and explicit missing requirements. |
| Mandatory skills | `mandatory_skills_not_stated`, `mandatory_skill_list_empty` | Separates an omitted skill requirement from a requirement section with no extractable taxonomy skills. |
| Preferred skills | `preferred_skill_coverage` | Fraction of stated preferred skills found; kept separate from mandatory coverage. |
| Preferred skills | `matched_preferred_skill_count`, `missing_preferred_skill_count` | Counts known preferred-skill overlap and gaps without merging them with must-haves. |
| Preferred skills | `preferred_skills_not_stated`, `preferred_skill_list_empty` | Distinguishes absent preferred criteria from a stated but empty taxonomy list. |
| Skill overlap | `resume_skills_missing` | No canonical skill could be extracted from the resume. |
| Skill overlap | `skill_jaccard` | Jaccard similarity between resume skills and the union of stated mandatory and preferred skills. |
| Skill overlap | `weighted_skill_overlap` | Required-skill coverage weighted by the inverse square root of the skill's taxonomy-category size. |
| Skill overlap | `related_skill_coverage` | Mandatory coverage where an exact match scores 1 and a skill in a curated related group scores 0.5. |
| Open-vocabulary skills | `open_mandatory_coverage`, `open_preferred_coverage` | Coverage of stated requirement terms outside the skill vocabulary, matched by normalized literal text or high-confidence fuzzy matching. |
| Open-vocabulary skills | `open_term_count`, `open_terms_missing` | Number of distinct outside-vocabulary requirements and the number not found in the resume; these are unverified evidence, not confirmed skill mismatches. |
| Open-vocabulary skills | `open_terms_not_stated`, `open_mandatory_not_stated`, `open_preferred_not_stated` | Flags for missing open-vocabulary criteria; associated coverage/count features remain NaN when the corresponding open terms are absent. |
| Text similarity | `tfidf_cosine` | Cosine similarity for resume and JD TF-IDF vectors. Vectorizer vocabulary and IDF are fitted on training-fold documents only. |
| Text similarity | `embedding_text_cosine` | Cosine similarity of cached all-MiniLM-L6-v2 embeddings for full resume and JD text. |
| Text similarity | `embedding_skills_cosine` | Embedding cosine between the resume skills section (or extracted skills when no section exists) and parsed requirements. |
| Experience | `experience_gap` | Stated resume years minus stated JD minimum; positive values mean more years than the minimum, negative values mean a shortfall. |
| Experience | `experience_ratio` | Resume years divided by the JD minimum when the minimum is greater than zero. |
| Experience | `experience_missing`, `experience_requirement_missing` | Separate flags for unstated resume experience and unstated JD minimum experience. |
| Education | `education_match` | 1 when the stated degree meets the stated requirement, 0 for an explicit shortfall, and NaN when either level is unknown. |
| Education | `education_missing`, `education_requirement_missing` | Separate flags for absent resume education and absent JD degree requirement. |
| Role and title | `role_family_similarity` | 1 for the same family, 0.5 for curated adjacent families, 0 for unrelated stated families, and NaN when unknown. |
| Role and title | `role_family_missing` | At least one role family could not be identified. |
| Role and title | `title_similarity` | Jaccard overlap of resume headline and job title tokens after removing generic seniority and role suffixes. |
| Resume shape | `resume_length_chars`, `resume_length_words` | Document-size indicators for layout and verbosity variation. |
| Resume shape | `skill_density` | Extracted taxonomy skills divided by resume word count; NaN when skill evidence is missing. |
| Resume shape | `keyword_stuffing_indicator` | Fraction of listed resume skills without a corresponding mention in the experience or projects section; NaN if neither context section or the skills evidence is available. |
| Resume shape | `skills_section_missing`, `experience_section_missing` | Section-presence flags that keep absent sections distinguishable from empty matches. |
| Embedding inputs | `skills_section_embedding_missing`, `requirements_embedding_missing` | Flags for missing text views used by the skills-to-requirements embedding comparison. |

Category weighting and soft skill relations are heuristic, not evidence that
adjacent skills are interchangeable. Similarity features should be evaluated
with the provided job-grouped splits, and all learned preprocessing must remain
inside each training fold.
