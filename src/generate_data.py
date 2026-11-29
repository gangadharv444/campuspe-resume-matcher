"""Generate a deterministic, fully synthetic resume-to-job suitability dataset."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.skills_taxonomy import (
    ALIASES,
    FAMILY_RELATIONSHIPS,
    SKILL_TAXONOMY,
    skills_for_family,
)


FAMILIES = tuple(SKILL_TAXONOMY)
UNSEEN_TEST_FAMILIES = {"design", "operations"}
LABELS = ("Unsuitable", "Partially Suitable", "Suitable")
PAIR_FIELDS = ("job_family", "pair_id", "jd_id", "resume_id", "label", "score", "split")
LAYOUTS = (
    ("Profile", "Core Skills", "Experience", "Education"),
    ("Professional Summary", "Technical Toolkit", "Career History", "Academic Background"),
    ("About Me", "Areas of Expertise", "Selected Work", "Education & Training"),
    ("Summary", "Skills", "Employment", "Qualifications"),
    ("Career Objective", "Tools and Methods", "Project Highlights", "Education"),
)
SENIORITIES = ("Entry", "Associate", "Mid-level", "Senior", "Lead")
DEGREES = ("high school", "associate degree", "bachelor's degree", "master's degree", "doctoral degree", "bootcamp certificate")
DEGREE_RANK = {
    "high school": 0,
    "bootcamp certificate": 0,
    "associate degree": 1,
    "bachelor's degree": 2,
    "master's degree": 3,
    "doctoral degree": 4,
}
SCENARIOS = (
    ("relevant", 35),
    ("career_switcher", 12),
    ("keyword_stuffer", 10),
    ("synonym_resume", 10),
    ("overqualified", 8),
    ("missing_info", 10),
    ("typo_heavy", 8),
    ("sparse", 7),
)
SKILL_SURFACE_FORMS = {
    "machine learning": ("ML", "machine-learning"),
    "natural language processing": ("NLP",),
    "computer vision": ("CV",),
    "JavaScript": ("JS", "javascript"),
    "TypeScript": ("TS",),
    "Kubernetes": ("k8s",),
    "Amazon Web Services": ("AWS",),
    "Google Cloud Platform": ("GCP",),
    "search engine optimization": ("SEO",),
    "search engine marketing": ("SEM",),
    "conversion rate optimization": ("CRO",),
    "applicant tracking systems": ("ATS",),
    "accounts payable": ("AP",),
    "accounts receivable": ("AR",),
    "UX research": ("UX",),
    "UI design": ("UI",),
}
TYPO_REPLACEMENTS = {
    "JavaScript": "Javascrpt",
    "TypeScript": "Typescript",
    "Kubernetes": "Kubernets",
    "Python": "Pyhton",
    "financial modeling": "financial modling",
    "recruitment": "recrutiment",
    "Figma": "Figm",
}


def _format_list(values: list[str], rng: random.Random) -> str:
    """Vary requirement prose to avoid making labels depend on one template."""
    if not values:
        return "general professional experience"
    if len(values) == 1:
        return values[0]
    separator = rng.choice((", ", " / ", "; "))
    return separator.join(values[:-1]) + f" and {values[-1]}"


def _make_job_description(
    jd_id: str,
    family: str,
    index: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Produce structured latent requirements and their varied free-text rendering."""
    skills = list(skills_for_family(family))
    mandatory = rng.sample(skills, k=4)
    preferred = rng.sample([skill for skill in skills if skill not in mandatory], k=2)
    seniority = SENIORITIES[index % len(SENIORITIES)]
    minimum_years = rng.choice((0, 1, 2, 3, 5, 7, 10))
    degree_required = rng.choices((None, "bachelor's degree", "master's degree"), weights=(5, 4, 1), k=1)[0]
    title = f"{seniority} {family.title()} Specialist"
    style = index % 4
    mandatory_text = _format_list(mandatory, rng)
    preferred_text = _format_list(preferred, rng)
    degree_text = degree_required or "no specific degree"

    if style == 0:
        text = (
            f"{title}\nRole family: {family}\nSeniority: {seniority}\n"
            f"Minimum experience: {minimum_years} years.\n"
            f"Required skills: {mandatory_text}.\n"
            f"Preferred skills: {preferred_text}.\n"
            f"Education: {degree_text}."
        )
    elif style == 1:
        text = (
            f"We are hiring a {title} ({family}). Candidates should bring at least "
            f"{minimum_years} years of experience and demonstrate {mandatory_text}. "
            f"Knowledge of {preferred_text} is a plus. A {degree_text} is required "
            f"where specified by the role."
        )
    elif style == 2:
        text = (
            f"POSITION — {title}\n\nMust have\n• {mandatory[0]}\n• {mandatory[1]}\n"
            f"• {mandatory[2]}\n• {mandatory[3]}\n\nNice to have: {preferred_text}.\n"
            f"Experience: {minimum_years}+ years. Education: {degree_text}.\n"
            f"Team: {family}; level: {seniority}."
        )
    else:
        text = (
            f"{title} | {seniority} | {family}\n"
            f"Core requirements ({minimum_years}+ years): {mandatory_text}.\n"
            f"Bonus background: {preferred_text}. Education requirement: {degree_text}."
        )
    return {
        "jd_id": jd_id,
        "family": family,
        "seniority": seniority,
        "minimum_years": minimum_years,
        "degree_required": degree_required,
        "mandatory": tuple(mandatory),
        "preferred": tuple(preferred),
        "text": text,
    }


def _scenario_for(index: int, rng: random.Random) -> str:
    """Distribute hard-case patterns across profiles instead of clustering them."""
    cycle = index % 100
    boundary = 0
    for scenario, share in SCENARIOS:
        boundary += share
        if cycle < boundary:
            return scenario
    return rng.choice(tuple(scenario for scenario, _ in SCENARIOS))


def _make_resume_profile(
    resume_id: str,
    family: str,
    index: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Separate latent capability from visible claims to model keyword stuffing."""
    scenario = _scenario_for(index, rng)
    own_skills = list(skills_for_family(family))
    source_family = family
    if scenario == "career_switcher":
        source_family = rng.choice(FAMILY_RELATIONSHIPS[family])
    source_skills = list(skills_for_family(source_family))
    skill_count = rng.randint(8, 15)
    if scenario == "sparse":
        skill_count = rng.randint(2, 5)
    if scenario == "career_switcher":
        true_skills = set(rng.sample(source_skills, k=min(skill_count, len(source_skills))))
        true_skills.update(rng.sample(own_skills, k=2))
    else:
        true_skills = set(rng.sample(own_skills, k=min(skill_count, len(own_skills))))

    claimed_skills = set(true_skills)
    if scenario == "keyword_stuffer":
        claimed_skills.update(rng.sample(own_skills, k=8))
    if scenario == "sparse":
        claimed_skills = set(
            rng.sample(
                sorted(true_skills, key=str.casefold),
                k=min(3, len(true_skills)),
            )
        )

    years: int | None = rng.randint(0, 15)
    if scenario == "overqualified":
        years = rng.randint(16, 25)
    if scenario == "missing_info":
        years = None
    degree: str | None = rng.choices(
        DEGREES,
        weights=(5, 10, 48, 23, 3, 11),
        k=1,
    )[0]
    if scenario == "missing_info" and rng.random() < 0.7:
        degree = None

    return {
        "resume_id": resume_id,
        "family": family,
        "source_family": source_family,
        "scenario": scenario,
        "true_skills": true_skills,
        "claimed_skills": claimed_skills,
        "years": years,
        "degree": degree,
    }


def _surface_skill(skill: str, scenario: str, rng: random.Random) -> str:
    """Retain realistic shorthand and typos while preserving canonical latent skills."""
    aliases = SKILL_SURFACE_FORMS.get(skill, ())
    if aliases and rng.random() < 0.42:
        return rng.choice(aliases)
    if scenario == "typo_heavy" and skill in TYPO_REPLACEMENTS and rng.random() < 0.5:
        return TYPO_REPLACEMENTS[skill]
    return skill


def _render_resume(profile: dict[str, Any], rng: random.Random) -> str:
    """Create varied resume layouts without leaking the latent label attributes."""
    layout = rng.choice(LAYOUTS)
    scenario = profile["scenario"]
    claimed = sorted(profile["claimed_skills"], key=str.casefold)
    rng.shuffle(claimed)
    rendered_skills = [_surface_skill(skill, scenario, rng) for skill in claimed]
    if scenario == "keyword_stuffer":
        rendered_skills.extend(
            ("strategic thinker", "results-driven", "fast learner", "cross-functional")
        )
    summary = (
        f"{profile['family'].title()} professional with experience in "
        f"{_format_list(rendered_skills[:3], rng)}."
    )
    skills_section = " | ".join(rendered_skills)
    projects = (
        f"Selected work: delivered improvements using "
        f"{_format_list(rendered_skills[1:4], rng)}."
    )
    experience = (
        f"Experience: {profile['years']} years across {profile['family']} roles."
        if profile["years"] is not None
        else ""
    )
    education = f"Education: {profile['degree']}." if profile["degree"] else ""
    if scenario == "career_switcher":
        summary = (
            f"Transitioning from {profile['source_family']} into {profile['family']}; "
            f"transferable experience includes {skills_section[:90]}."
        )
    sections = {
        layout[0]: summary,
        layout[1]: skills_section,
        layout[2]: experience + (f"\n{projects}" if rng.random() < 0.65 else ""),
        layout[3]: education,
    }

    if scenario == "missing_info":
        sections.pop(layout[2], None)
        if rng.random() < 0.5:
            sections.pop(layout[3], None)
    if scenario == "sparse":
        sections.pop(layout[0], None)
        sections.pop(layout[3], None)

    style = rng.randrange(3)
    chunks: list[str] = []
    for heading, content in sections.items():
        if not content:
            continue
        if style == 0:
            body = "\n".join(f"- {item.strip()}" for item in content.split("|"))
        elif style == 1:
            body = content.replace(" | ", ", ")
        else:
            body = content
        chunks.append(f"{heading.upper()}\n{body}")
    return "\n\n".join(chunks)


def _domain_relevance(profile: dict[str, Any], family: str) -> float:
    """Credit direct and adjacent experience without treating all fields as equivalent."""
    profile_family = profile["family"]
    if profile_family == family:
        return 0.78 if profile["scenario"] == "career_switcher" else 1.0
    if family in FAMILY_RELATIONSHIPS[profile_family]:
        return 0.68
    return 0.18


def _latent_score(profile: dict[str, Any], job: dict[str, Any]) -> float:
    """Use only hidden capability attributes so visible keyword stuffing cannot set labels."""
    mandatory = job["mandatory"]
    coverage = sum(skill in profile["true_skills"] for skill in mandatory) / len(mandatory)
    minimum_years = job["minimum_years"]
    years = profile["years"]
    if years is None:
        experience = 0.72
    elif minimum_years == 0 or years >= minimum_years:
        experience = 0.9 if years > minimum_years + 10 else 1.0
    else:
        experience = max(0.35, 0.45 + 0.55 * years / max(minimum_years, 1))

    required_degree = job["degree_required"]
    degree = profile["degree"]
    if required_degree is None or degree is None:
        qualification = 0.8 if required_degree else 1.0
    elif DEGREE_RANK[degree] >= DEGREE_RANK[required_degree]:
        qualification = 1.0
    else:
        qualification = 0.25
    relevance = _domain_relevance(profile, job["family"])
    return 0.42 * coverage + 0.23 * experience + 0.15 * qualification + 0.20 * relevance


def _base_label(score: float) -> str:
    """Keep class thresholds identical for stratification and final labeling."""
    if score >= 0.70:
        return "Suitable"
    if score >= 0.45:
        return "Partially Suitable"
    return "Unsuitable"


def _label_for(score: float, rng: random.Random) -> tuple[str, bool]:
    """Map the latent score to classes and apply bounded, auditable label noise."""
    label = _base_label(score)
    if rng.random() < 0.06:
        label = {
            "Suitable": "Partially Suitable",
            "Partially Suitable": rng.choice(("Suitable", "Unsuitable")),
            "Unsuitable": "Partially Suitable",
        }[label]
        return label, True
    return label, False


def _choose_profiles(
    job: dict[str, Any],
    pools: dict[str, list[dict[str, Any]]],
    per_job: int,
    usage: Counter[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Stratify latent fit classes to prevent a majority class dominating training."""
    candidates = [profile for family in FAMILIES for profile in pools[family]]
    targets = {
        "Suitable": per_job // 3,
        "Partially Suitable": per_job // 3,
        "Unsuitable": per_job - 2 * (per_job // 3),
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for label, target in targets.items():
        class_candidates = [
            profile
            for profile in candidates
            if profile["resume_id"] not in selected_ids
            and _base_label(_latent_score(profile, job)) == label
        ]
        rng.shuffle(class_candidates)
        class_candidates.sort(key=lambda profile: usage[profile["resume_id"]])
        chosen = class_candidates[:target]
        selected.extend(chosen)
        selected_ids.update(profile["resume_id"] for profile in chosen)

    if len(selected) < per_job:
        remaining = [profile for profile in candidates if profile["resume_id"] not in selected_ids]
        rng.shuffle(remaining)
        remaining.sort(key=lambda profile: usage[profile["resume_id"]])
        selected.extend(remaining[: per_job - len(selected)])
    rng.shuffle(selected)
    return selected[:per_job]


def _choose_test_jobs(jobs: list[dict[str, Any]], seed: int) -> set[str]:
    """Balance regular test seniority without consuming the generation RNG stream."""
    split_rng = random.Random(seed)
    selected: set[str] = set()
    seniority_counts: Counter[str] = Counter()
    families = dict.fromkeys(
        job["family"] for job in jobs if job["family"] not in UNSEEN_TEST_FAMILIES
    )
    for family in families:
        family_jobs = [job for job in jobs if job["family"] == family]
        test_count = len(family_jobs) // 5
        by_seniority: dict[str, list[dict[str, Any]]] = {}
        for job in family_jobs:
            by_seniority.setdefault(job["seniority"], []).append(job)
        for candidates in by_seniority.values():
            candidates.sort(key=lambda job: job["jd_id"])
        for _ in range(test_count):
            available = [
                level for level, candidates in by_seniority.items() if candidates
            ]
            lowest_count = min(seniority_counts[level] for level in available)
            balanced_levels = sorted(
                level for level in available if seniority_counts[level] == lowest_count
            )
            level = split_rng.choice(balanced_levels)
            job = split_rng.choice(by_seniority[level])
            selected.add(job["jd_id"])
            by_seniority[level].remove(job)
            seniority_counts[level] += 1
    return selected


def generate_dataset(
    output_dir: Path,
    *,
    n_jobs: int = 150,
    n_resumes: int = 1500,
    pairs_per_job: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Write all synthetic source documents and grouped pair labels reproducibly."""
    family_count = len(FAMILIES)
    if n_jobs < family_count or n_jobs % family_count:
        raise ValueError(f"n_jobs must be a positive multiple of {family_count}.")
    if n_resumes < family_count or n_resumes % family_count:
        raise ValueError(f"n_resumes must be a positive multiple of {family_count}.")
    if pairs_per_job < 1:
        raise ValueError("pairs_per_job must be at least 1.")

    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = output_dir / "resumes"
    jd_dir = output_dir / "jds"
    resume_dir.mkdir(parents=True, exist_ok=True)
    jd_dir.mkdir(parents=True, exist_ok=True)
    profiles_by_family: dict[str, list[dict[str, Any]]] = {family: [] for family in FAMILIES}

    resumes_per_family = n_resumes // family_count
    for family_index, family in enumerate(FAMILIES):
        for local_index in range(resumes_per_family):
            profile_index = family_index * resumes_per_family + local_index
            resume_id = f"resume_{profile_index + 1:05d}"
            profile = _make_resume_profile(resume_id, family, profile_index, rng)
            profiles_by_family[family].append(profile)
            (resume_dir / f"{resume_id}.txt").write_text(
                _render_resume(profile, rng) + "\n",
                encoding="utf-8",
            )

    jobs: list[dict[str, Any]] = []
    jobs_per_family = n_jobs // family_count
    for family_index, family in enumerate(FAMILIES):
        for local_index in range(jobs_per_family):
            jd_id = f"jd_{family_index * jobs_per_family + local_index + 1:04d}"
            job = _make_job_description(jd_id, family, local_index, rng)
            jobs.append(job)
            (jd_dir / f"{jd_id}.txt").write_text(job["text"] + "\n", encoding="utf-8")
    test_jd_ids = _choose_test_jobs(jobs, seed + 1)
    split_by_jd = {
        job["jd_id"]: (
            "test_unseen_family"
            if job["family"] in UNSEEN_TEST_FAMILIES
            else "test" if job["jd_id"] in test_jd_ids else "train"
        )
        for job in jobs
    }

    minimum_pool = min(len(profiles) for profiles in profiles_by_family.values())
    largest_quota = max(round(pairs_per_job * 0.40), pairs_per_job - round(pairs_per_job * 0.40) - round(pairs_per_job * 0.20))
    if minimum_pool < largest_quota:
        raise ValueError(
            f"Each family needs at least {largest_quota} resumes for pairs_per_job={pairs_per_job}."
        )

    profile_by_id = {
        profile["resume_id"]: profile
        for profiles in profiles_by_family.values()
        for profile in profiles
    }
    usage: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    noise_count = 0
    pair_rows: list[dict[str, Any]] = []
    for job in jobs:
        selected = _choose_profiles(job, profiles_by_family, pairs_per_job, usage, rng)
        for profile in selected:
            usage[profile["resume_id"]] += 1
            latent_score = _latent_score(profile, job)
            noisy_label, changed = _label_for(latent_score, rng)
            noise_count += int(changed)
            observed_score = max(0, min(100, round(latent_score * 100 + rng.uniform(-5, 5))))
            split = split_by_jd[job["jd_id"]]
            pair_id = f"pair_{len(pair_rows) + 1:06d}"
            pair_rows.append(
                {
                    "job_family": job["family"],
                    "pair_id": pair_id,
                    "jd_id": job["jd_id"],
                    "resume_id": profile["resume_id"],
                    "label": noisy_label,
                    "score": observed_score,
                    "split": split,
                }
            )
            class_counts[noisy_label] += 1

    pairs_path = output_dir / "pairs.csv"
    with pairs_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(pair_rows)

    duplicate_pairs = len(pair_rows) - len({(row["jd_id"], row["resume_id"]) for row in pair_rows})
    summary = {
        "pair_count": len(pair_rows),
        "resume_count": len(profile_by_id),
        "job_count": len(jobs),
        "class_counts": dict(class_counts),
        "label_noise_count": noise_count,
        "label_noise_rate": noise_count / len(pair_rows),
        "duplicate_job_resume_pairs": duplicate_pairs,
        "unseen_family_pairs": sum(row["split"] == "test_unseen_family" for row in pair_rows),
        "seniority_distribution_by_split": {
            split: dict(
                Counter(
                    job["seniority"]
                    for job in jobs
                    if split_by_jd[job["jd_id"]] == split
                )
            )
            for split in ("train", "test", "test_unseen_family")
        },
        "output_dir": str(output_dir),
    }
    if duplicate_pairs:
        raise RuntimeError(f"Generated {duplicate_pairs} duplicate job-resume pairs.")
    return summary


def main() -> None:
    """Expose reproducible generation options for local use and Make."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--jobs", type=int, default=150)
    parser.add_argument("--resumes", type=int, default=1500)
    parser.add_argument("--pairs-per-job", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = generate_dataset(
        args.output_dir,
        n_jobs=args.jobs,
        n_resumes=args.resumes,
        pairs_per_job=args.pairs_per_job,
        seed=args.seed,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
