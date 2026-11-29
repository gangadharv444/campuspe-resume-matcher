"""Explore generated pair labels and save evidence-backed plots and findings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, kruskal, spearmanr

from src.features import PairFeatureBuilder, load_pair_texts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_ORDER = ("Unsuitable", "Partially Suitable", "Suitable")
LABEL_ORDINAL = {label: index for index, label in enumerate(LABEL_ORDER)}
SCORE_CLASS_THRESHOLDS = (45, 70)
FIGURE_DPI = 180


def _save_figure(figure: plt.Figure, destination: Path) -> None:
    """Keep the report's linked figures stable and usable in headless runs."""
    figure.savefig(destination, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def _percent(numerator: int | float, denominator: int | float) -> str:
    """Format observed rates without inventing a value for empty groups."""
    if denominator == 0:
        return "n/a"
    return f"{100 * numerator / denominator:.1f}%"


def _format_p_value(value: float) -> str:
    """Avoid displaying underflowed p-values as literal zero."""
    if value == 0:
        return "< 1e-300"
    if value < 0.001:
        return f"= {value:.2e}"
    return f"= {value:.4f}"


def _class_balance_plot(frame: pd.DataFrame, path: Path) -> tuple[pd.Series, str]:
    """Plot observed class counts and return the most and least common classes."""
    counts = frame["label"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(counts.index, counts.values, color=("#718096", "#ed8936", "#38a169"))
    axis.set(title="Observed pair-label balance", xlabel="Label", ylabel="Pair count")
    axis.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=3)
    figure.tight_layout()
    _save_figure(figure, path)
    return counts, counts.idxmax()


def _score_by_family_plot(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Show the generated score distribution for each job family."""
    family_order = (
        frame.groupby("job_family")["score"]
        .median()
        .sort_values()
        .index.tolist()
    )
    summary = frame.groupby("job_family")["score"].agg(["count", "median", "mean", "std"])
    figure, axis = plt.subplots(figsize=(13, 6))
    sns.boxplot(
        data=frame,
        x="job_family",
        y="score",
        order=family_order,
        color="#7aa6c2",
        showfliers=True,
        ax=axis,
    )
    axis.set(title="Pair score distribution by job family", xlabel="Job family", ylabel="Score (0–100)")
    axis.tick_params(axis="x", rotation=55)
    figure.tight_layout()
    _save_figure(figure, path)
    return summary


def _feature_correlation_plot(frame: pd.DataFrame, path: Path) -> pd.Series:
    """Plot Spearman correlations between numeric pair features and ordinal labels."""
    features = frame.select_dtypes(include="number").drop(
        columns=["score", "label_ordinal", "score_implied_label"],
        errors="ignore",
    )
    features = features.loc[:, features.nunique(dropna=True) > 1]
    correlations = features.corrwith(frame["label_ordinal"], method="spearman").dropna()
    correlations = correlations.sort_values()
    figure, axis = plt.subplots(figsize=(7, max(8, 0.28 * len(correlations))))
    sns.heatmap(
        correlations.to_frame("Ordinal label"),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        cbar_kws={"label": "Spearman correlation"},
        ax=axis,
    )
    axis.set(title="Feature association with ordered label", xlabel="", ylabel="Feature")
    figure.tight_layout()
    _save_figure(figure, path)
    return correlations


def _coverage_plot(frame: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare label mix across explicit mandatory-coverage bands."""
    coverage = frame["mandatory_skill_coverage"]
    bins = pd.cut(
        coverage,
        bins=[-0.001, 0.25, 0.50, 0.75, 1.001],
        labels=["0–25%", "25–50%", "50–75%", "75–100%"],
        include_lowest=True,
    ).astype(object)
    bins.loc[coverage.isna()] = "Not extractable"
    order = ["0–25%", "25–50%", "50–75%", "75–100%", "Not extractable"]
    table = pd.crosstab(bins, frame["label"]).reindex(
        index=order,
        columns=LABEL_ORDER,
        fill_value=0,
    )
    proportions = table.div(table.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    figure, axis = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(proportions))
    colors = ("#718096", "#ed8936", "#38a169")
    for label, color in zip(LABEL_ORDER, colors):
        values = proportions[label].to_numpy()
        axis.bar(proportions.index, values, bottom=bottom, label=label, color=color)
        bottom += values
    axis.set(
        title="Label composition by mandatory-skill coverage",
        xlabel="Extracted mandatory coverage",
        ylabel="Share within coverage band",
        ylim=(0, 1),
    )
    axis.legend(title="Observed label", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    _save_figure(figure, path)
    return table, proportions


def _tfidf_stuffing_plot(
    frame: pd.DataFrame,
    path: Path,
) -> tuple[float, float, pd.DataFrame, float]:
    """Contrast lexical similarity with labels for high and low unsupported-skill ratios."""
    measured = frame["keyword_stuffing_indicator"].notna()
    frame.loc[:, "keyword_support_group"] = "Not measurable"
    frame.loc[measured & (frame["keyword_stuffing_indicator"] >= 0.5), "keyword_support_group"] = (
        "High unsupported-skill ratio"
    )
    frame.loc[measured & (frame["keyword_stuffing_indicator"] < 0.5), "keyword_support_group"] = (
        "Lower unsupported-skill ratio"
    )
    similarity = frame["tfidf_cosine"]
    label_values = frame["label"].map(LABEL_ORDINAL)
    rho = float(similarity.corr(label_values, method="spearman"))
    cutoff = float(similarity.quantile(0.75))
    high_similarity = frame.loc[similarity >= cutoff]
    comparable = high_similarity.loc[high_similarity["keyword_support_group"] != "Not measurable"]
    rate_table = (
        comparable.groupby("keyword_support_group", observed=False)["label"]
        .agg(
            n="count",
            suitable=lambda labels: labels.eq("Suitable").mean(),
            unsuitable=lambda labels: labels.eq("Unsuitable").mean(),
        )
        .reindex(["High unsupported-skill ratio", "Lower unsupported-skill ratio"])
    )

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(
        data=frame,
        x="label",
        y="tfidf_cosine",
        order=LABEL_ORDER,
        hue="keyword_support_group",
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set(
        title="TF–IDF similarity by label and skill context",
        xlabel="Observed label",
        ylabel="Resume–JD TF–IDF cosine",
    )
    axes[0].legend(title="Skills absent from experience", fontsize=8)

    plot_table = rate_table.dropna(subset=["n"])
    if not plot_table.empty:
        axes[1].bar(
            plot_table.index,
            plot_table["suitable"],
            color=("#c05621", "#2f855a"),
        )
        for index, row in enumerate(plot_table.itertuples()):
            axes[1].text(index, row.suitable, f"{row.suitable:.1%}\n(n={int(row.n)})", ha="center", va="bottom")
    axes[1].set(
        title=f"Suitable rate in top TF–IDF quartile (≥ {cutoff:.2f})",
        xlabel="Unsupported-skill heuristic",
        ylabel="Suitable share",
        ylim=(0, 1),
    )
    axes[1].tick_params(axis="x", rotation=15)
    figure.tight_layout()
    _save_figure(figure, path)
    return rho, cutoff, rate_table, int(measured.sum())


def _missing_experience_plot(frame: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare label proportions for stated and unstated resume experience."""
    experience_group = frame["experience_missing"].map(
        {0.0: "Experience stated", 1.0: "Experience not stated"}
    ).fillna("Unknown")
    table = pd.crosstab(experience_group, frame["label"]).reindex(
        index=["Experience stated", "Experience not stated", "Unknown"],
        columns=LABEL_ORDER,
        fill_value=0,
    )
    proportions = table.div(table.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    figure, axis = plt.subplots(figsize=(8, 5))
    proportions.plot(
        kind="bar",
        stacked=True,
        color=("#718096", "#ed8936", "#38a169"),
        ax=axis,
    )
    axis.set(
        title="Observed labels by experience-information availability",
        xlabel="Resume information",
        ylabel="Share within group",
        ylim=(0, 1),
    )
    axis.legend(title="Observed label", bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    _save_figure(figure, path)
    return table, proportions


def _anomaly_plot(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Highlight score-label disagreements and unusually long resumes."""
    score_label = pd.cut(
        frame["score"],
        bins=[-np.inf, SCORE_CLASS_THRESHOLDS[0] - 1, SCORE_CLASS_THRESHOLDS[1] - 1, np.inf],
        labels=LABEL_ORDER,
    ).astype(str)
    score_label = score_label.replace("nan", "Unknown")
    frame.loc[:, "score_implied_label"] = score_label
    frame.loc[:, "score_label_mismatch"] = frame["score_implied_label"] != frame["label"]
    q1 = float(frame["resume_length_words"].quantile(0.25))
    q3 = float(frame["resume_length_words"].quantile(0.75))
    upper_fence = q3 + 1.5 * (q3 - q1)
    frame.loc[:, "resume_length_outlier"] = frame["resume_length_words"] > upper_fence

    figure, axis = plt.subplots(figsize=(10, 6))
    colors = np.where(frame["score_label_mismatch"], "#c53030", "#4a5568")
    axis.scatter(
        frame["resume_length_words"],
        frame["score"],
        c=colors,
        alpha=0.35,
        s=18,
        linewidths=0,
    )
    axis.axvline(upper_fence, color="#805ad5", linestyle="--", label=f"Length IQR fence ({upper_fence:.0f} words)")
    axis.set(
        title="Score-label disagreements and resume-length outliers",
        xlabel="Resume length (words)",
        ylabel="Pair score (0–100)",
    )
    axis.scatter([], [], color="#c53030", label="Score-implied class differs from label")
    axis.scatter([], [], color="#4a5568", label="Score-implied class matches label")
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, path)
    return {
        "mismatch_count": int(frame["score_label_mismatch"].sum()),
        "mismatch_rate": float(frame["score_label_mismatch"].mean()),
        "length_fence": upper_fence,
        "length_outlier_count": int(frame["resume_length_outlier"].sum()),
        "q1_words": q1,
        "q3_words": q3,
    }


def _family_tests_plot(frame: pd.DataFrame, path: Path) -> dict[str, float | int]:
    """Test family-level label and score differences and plot class composition."""
    family_order = sorted(frame["job_family"].dropna().unique())
    contingency = pd.crosstab(frame["job_family"], frame["label"]).reindex(
        index=family_order,
        columns=LABEL_ORDER,
        fill_value=0,
    )
    chi_square, chi_p, degrees_freedom, _ = chi2_contingency(contingency)
    total = int(contingency.to_numpy().sum())
    minimum_dimension = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = float(np.sqrt(chi_square / (total * minimum_dimension))) if minimum_dimension > 0 else 0.0
    score_groups = [
        frame.loc[frame["job_family"] == family, "score"].dropna().to_numpy()
        for family in family_order
    ]
    score_groups = [group for group in score_groups if len(group)]
    kw_stat, kw_p = kruskal(*score_groups) if len(score_groups) > 1 else (float("nan"), float("nan"))

    proportions = contingency.div(contingency.sum(axis=1), axis=0)
    figure, axis = plt.subplots(figsize=(13, 6))
    proportions.plot(
        kind="bar",
        stacked=True,
        color=("#718096", "#ed8936", "#38a169"),
        ax=axis,
    )
    axis.set(
        title="Observed class composition by job family",
        xlabel="Job family",
        ylabel="Share within family",
        ylim=(0, 1),
    )
    axis.legend(title="Observed label", bbox_to_anchor=(1.02, 1), loc="upper left")
    axis.tick_params(axis="x", rotation=55)
    figure.tight_layout()
    _save_figure(figure, path)
    return {
        "chi_square": float(chi_square),
        "chi_p": float(chi_p),
        "chi_dof": int(degrees_freedom),
        "cramers_v": cramers_v,
        "kruskal_h": float(kw_stat),
        "kruskal_p": float(kw_p),
        "families": len(family_order),
    }


def _finding(heading: str, statistic: str, plot_name: str, interpretation: str) -> str:
    """Attach each interpretation to the statistic and plot that support it."""
    return (
        f"### {heading}\n\n"
        f"{statistic} {interpretation}\n\n"
        f"Plot: [figures/{plot_name}](figures/{plot_name})\n"
    )


def _write_findings(
    path: Path,
    frame: pd.DataFrame,
    class_counts: pd.Series,
    score_summary: pd.DataFrame,
    correlations: pd.Series,
    coverage_counts: pd.DataFrame,
    tfidf_summary: tuple[float, float, pd.DataFrame, int],
    experience_counts: pd.DataFrame,
    anomalies: dict[str, Any],
    family_tests: dict[str, float | int],
) -> None:
    """Write observed statistics alongside the plots created in the same run."""
    total = len(frame)
    most_common = class_counts.idxmax()
    least_common = class_counts.idxmin()
    family_medians = score_summary["median"]
    top_family = family_medians.idxmax()
    low_family = family_medians.idxmin()
    strongest_feature = correlations.abs().idxmax() if not correlations.empty else "none"
    strongest_rho = float(correlations[strongest_feature]) if not correlations.empty else float("nan")

    full_coverage = frame.loc[frame["mandatory_skill_coverage"] >= 1.0 - 1e-9]
    full_coverage_unsuitable = int(full_coverage["label"].eq("Unsuitable").sum())
    tfidf_rho, tfidf_cutoff, tfidf_groups, measured_count = tfidf_summary
    missing_count = int(frame["experience_missing"].eq(1).sum())
    missing_labels = experience_counts.loc["Experience not stated"]
    mismatch_count = anomalies["mismatch_count"]

    findings = [
        _finding(
            "Class balance",
            f"The corpus contains {total:,} pairs. **{most_common}** is the largest class "
            f"({class_counts[most_common]:,}; {_percent(class_counts[most_common], total)}), while "
            f"**{least_common}** is the smallest ({class_counts[least_common]:,}; "
            f"{_percent(class_counts[least_common], total)}).",
            "class_balance.png",
            "This describes the generated label mix, not the prevalence of outcomes in a real applicant pool.",
        ),
        _finding(
            "Score distribution by family",
            f"The median score ranges from {family_medians[low_family]:.1f} in **{low_family}** "
            f"to {family_medians[top_family]:.1f} in **{top_family}** "
            f"(range {family_medians.max() - family_medians.min():.1f} points).",
            "score_by_job_family.png",
            "The boxplots show the spread and median of generated scores within each family; this is descriptive, not a causal family effect.",
        ),
        _finding(
            "Feature correlations with label",
            f"The strongest absolute Spearman feature association with ordinal label was "
            f"`{strongest_feature}` (ρ={strongest_rho:.3f}).",
            "feature_label_correlations.png",
            "The heatmap contains pairwise feature correlations with the ordered label, not a predictive or causal importance ranking.",
        ),
        _finding(
            "Mandatory coverage is not sufficient",
            f"At full extracted mandatory coverage, {full_coverage_unsuitable:,} of "
            f"{len(full_coverage):,} pairs were labeled Unsuitable "
            f"({_percent(full_coverage_unsuitable, len(full_coverage))}).",
            "mandatory_coverage_by_label.png",
            "The plotted label mix shows that skill coverage alone does not determine labels; experience, qualification, domain, and intentional label noise also affect this synthetic target.",
        ),
        _finding(
            "TF–IDF similarity and unsupported skill claims",
            f"Overall TF–IDF similarity had Spearman ρ={tfidf_rho:.3f} with ordinal label. "
            f"The top-quartile similarity cutoff was {tfidf_cutoff:.3f}; the unsupported-skill "
            f"heuristic was measurable for {measured_count:,} pairs.",
            "tfidf_keyword_stuffing.png",
            _tfidf_interpretation(tfidf_groups),
        ),
        _finding(
            "Unstated experience",
            f"Experience was not extractable for {missing_count:,} pairs "
            f"({_percent(missing_count, total)}). Among those, "
            f"{_percent(missing_labels.get('Suitable', 0), missing_count)} were labeled Suitable.",
            "missing_experience_by_label.png",
            "The stacked bars compare observed label proportions; missing experience is reported as unknown rather than a confirmed shortfall.",
        ),
        _finding(
            "Score-label disagreements and outliers",
            f"{mismatch_count:,} pairs ({_percent(mismatch_count, total)}) had a score-implied class "
            f"different from the recorded label using 45/70 score cutoffs. The resume-length "
            f"IQR fence was {anomalies['length_fence']:.1f} words, with "
            f"{anomalies['length_outlier_count']:,} longer resumes.",
            "anomalies_outliers.png",
            "These are review flags, not automatically invalid records; the generator intentionally adds label and score noise.",
        ),
        _finding(
            "Differences across job families",
            f"A chi-square test of family by label gave χ²({family_tests['chi_dof']})="
            f"{family_tests['chi_square']:.2f}, p {_format_p_value(family_tests['chi_p'])}, "
            f"Cramér's V={family_tests['cramers_v']:.3f}. Kruskal–Wallis on scores gave "
            f"H={family_tests['kruskal_h']:.2f}, p {_format_p_value(family_tests['kruskal_p'])}.",
            "family_class_composition.png",
            "The tests quantify differences in this synthetic sample only; statistical significance does not establish real-world bias or practical importance.",
        ),
    ]
    path.write_text(
        "# Exploratory data findings\n\n"
        "This report was generated from the local synthetic `data/pairs.csv` and its "
        "resume/JD text files. Pair features were generated with TF–IDF fit on the "
        "training split only; descriptive statistics below use all labeled pairs. "
        "The keyword-stuffing measure is a heuristic ratio of listed skills not "
        "found in the experience section, not the generator's hidden scenario label. "
        "All findings describe these generated records and should not be generalized "
        "to real candidates or hiring outcomes.\n\n"
        + "\n".join(findings),
        encoding="utf-8",
    )


def _tfidf_interpretation(groups: pd.DataFrame) -> str:
    """Describe the observed top-similarity comparison without assuming its direction."""
    high = groups.loc["High unsupported-skill ratio"] if "High unsupported-skill ratio" in groups.index else None
    low = groups.loc["Lower unsupported-skill ratio"] if "Lower unsupported-skill ratio" in groups.index else None
    if high is None or pd.isna(high.get("n")):
        return "The companion panel reports the measured group rates where available; lexical similarity alone does not verify skill evidence."
    high_rate = float(high["suitable"])
    high_n = int(high["n"])
    if low is None or pd.isna(low.get("n")):
        return (
            f"Among comparable top-quartile pairs, the high unsupported-skill group had a "
            f"{high_rate:.1%} Suitable rate (n={high_n}); the panel makes clear that lexical "
            "similarity alone does not verify skill evidence."
        )
    low_rate = float(low["suitable"])
    low_n = int(low["n"])
    direction = "lower" if high_rate < low_rate else "higher"
    return (
        f"Within the top similarity quartile, the high unsupported-skill group had a "
        f"{high_rate:.1%} Suitable rate (n={high_n}) versus {low_rate:.1%} "
        f"(n={low_n}) for the lower-ratio group. The high-ratio group's observed "
        f"Suitable rate was {direction}; this contrast shows why lexical similarity "
        "should be read alongside contextual skill evidence."
    )


def run_eda(
    data_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> Path:
    """Generate evidence-based plots and findings from the persisted synthetic corpus."""
    root = PROJECT_ROOT
    data_path = Path(data_dir) if data_dir is not None else root / "data"
    report_path = Path(reports_dir) if reports_dir is not None else root / "reports"
    pairs_path = data_path / "pairs.csv"
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Pair dataset not found: {pairs_path}")

    pairs = pd.read_csv(pairs_path)
    required_columns = {"pair_id", "jd_id", "resume_id", "job_family", "label", "score", "split"}
    missing_columns = required_columns - set(pairs.columns)
    if missing_columns:
        raise ValueError(f"pairs.csv is missing required columns: {sorted(missing_columns)}")
    unexpected_labels = set(pairs["label"].dropna()) - set(LABEL_ORDER)
    if unexpected_labels:
        raise ValueError(f"Unexpected labels in pairs.csv: {sorted(unexpected_labels)}")

    documents = load_pair_texts(pairs, data_path)
    training = documents.loc[documents["split"].eq("train")]
    feature_builder = PairFeatureBuilder(include_embeddings=False)
    feature_builder.fit(training)
    features = feature_builder.transform(documents)
    frame = pd.concat(
        [pairs.reset_index(drop=True), features.reset_index(drop=True)],
        axis=1,
    )
    frame["label_ordinal"] = frame["label"].map(LABEL_ORDINAL).astype(float)
    report_path.mkdir(parents=True, exist_ok=True)
    figures_path = report_path / "figures"
    figures_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    class_counts, _ = _class_balance_plot(frame, figures_path / "class_balance.png")
    score_summary = _score_by_family_plot(frame, figures_path / "score_by_job_family.png")
    correlations = _feature_correlation_plot(frame, figures_path / "feature_label_correlations.png")
    coverage_counts, _ = _coverage_plot(frame, figures_path / "mandatory_coverage_by_label.png")
    tfidf_summary = _tfidf_stuffing_plot(frame, figures_path / "tfidf_keyword_stuffing.png")
    experience_counts, _ = _missing_experience_plot(frame, figures_path / "missing_experience_by_label.png")
    anomalies = _anomaly_plot(frame, figures_path / "anomalies_outliers.png")
    family_tests = _family_tests_plot(frame, figures_path / "family_class_composition.png")
    findings_path = report_path / "eda_findings.md"
    _write_findings(
        findings_path,
        frame,
        class_counts,
        score_summary,
        correlations,
        coverage_counts,
        tfidf_summary,
        experience_counts,
        anomalies,
        family_tests,
    )
    return findings_path


def main() -> None:
    """Expose the EDA run through the Makefile and command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    arguments = parser.parse_args()
    findings_path = run_eda(arguments.data_dir, arguments.reports_dir)
    print(f"EDA findings written to {findings_path}")


if __name__ == "__main__":
    main()
