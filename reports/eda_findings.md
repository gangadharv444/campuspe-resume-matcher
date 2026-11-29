# Exploratory data findings

This report was generated from the local synthetic `data/pairs.csv` and its resume/JD text files. Pair features were generated with TF–IDF fit on the training split only; descriptive statistics below use all labeled pairs. The keyword-stuffing measure is a heuristic ratio of listed skills not found in the experience section, not the generator's hidden scenario label. All findings describe these generated records and should not be generalized to real candidates or hiring outcomes.

### Class balance

The corpus contains 6,000 pairs. **Partially Suitable** is the largest class (2,088; 34.8%), while **Suitable** is the smallest (1,872; 31.2%). This describes the generated label mix, not the prevalence of outcomes in a real applicant pool.

Plot: [figures/class_balance.png](figures/class_balance.png)

### Score distribution by family

The median score ranges from 50.0 in **data and machine learning** to 51.0 in **DevOps and cloud** (range 1.0 points). The boxplots show the spread and median of generated scores within each family; this is descriptive, not a causal family effect.

Plot: [figures/score_by_job_family.png](figures/score_by_job_family.png)

### Feature correlations with label

The strongest absolute Spearman feature association with ordinal label was `role_family_similarity` (ρ=0.866). The heatmap contains pairwise feature correlations with the ordered label, not a predictive or causal importance ranking.

Plot: [figures/feature_label_correlations.png](figures/feature_label_correlations.png)

### Mandatory coverage is not sufficient

At full extracted mandatory coverage, 0 of 126 pairs were labeled Unsuitable (0.0%). The plotted label mix shows that skill coverage alone does not determine labels; experience, qualification, domain, and intentional label noise also affect this synthetic target.

Plot: [figures/mandatory_coverage_by_label.png](figures/mandatory_coverage_by_label.png)

### TF–IDF similarity and unsupported skill claims

Overall TF–IDF similarity had Spearman ρ=0.733 with ordinal label. The top-quartile similarity cutoff was 0.187; the unsupported-skill heuristic was measurable for 5,396 pairs. Among comparable top-quartile pairs, the high unsupported-skill group had a 84.7% Suitable rate (n=1364); the panel makes clear that lexical similarity alone does not verify skill evidence.

Plot: [figures/tfidf_keyword_stuffing.png](figures/tfidf_keyword_stuffing.png)

### Unstated experience

Experience was not extractable for 604 pairs (10.1%). Among those, 29.8% were labeled Suitable. The stacked bars compare observed label proportions; missing experience is reported as unknown rather than a confirmed shortfall.

Plot: [figures/missing_experience_by_label.png](figures/missing_experience_by_label.png)

### Score-label disagreements and outliers

728 pairs (12.1%) had a score-implied class different from the recorded label using 45/70 score cutoffs. The resume-length IQR fence was 111.5 words, with 23 longer resumes. These are review flags, not automatically invalid records; the generator intentionally adds label and score noise.

Plot: [figures/anomalies_outliers.png](figures/anomalies_outliers.png)

### Differences across job families

A chi-square test of family by label gave χ²(18)=3.37, p = 0.9999, Cramér's V=0.017. Kruskal–Wallis on scores gave H=2.63, p = 0.9772. The tests quantify differences in this synthetic sample only; statistical significance does not establish real-world bias or practical importance.

Plot: [figures/family_class_composition.png](figures/family_class_composition.png)
