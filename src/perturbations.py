"""Seeded text changes for augmentation and robustness checks."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.preprocess import SECTION_HEADINGS
from src.skills_taxonomy import ALIASES, EXTENDED_ALIASES, SKILL_TAXONOMY


ALL_PERTURBATIONS = (
    "remove_family",
    "layout",
    "aliases",
    "distractors",
    "remove_skills",
    "shuffle_sections",
)
TRAINING_PERTURBATIONS = (
    "remove_family",
    "layout",
    "aliases",
    "distractors",
)
_DISTRACTORS = (
    "Outside work, I enjoy hiking and cooking.",
    "I like reading fiction and visiting local museums.",
    "On weekends, I spend time gardening and cycling.",
    "I enjoy learning about history and exploring new places.",
    "My personal interests include music and outdoor activities.",
)
_EXTRA_HEADINGS = {
    "requirements",
    "required skills",
    "preferred skills",
    "minimum qualifications",
    "seniority",
    "role family",
}
_HEADING_TO_SECTION = {
    re.sub(r"[^a-z0-9]+", " ", heading.casefold()).strip(): section
    for section, headings in SECTION_HEADINGS.items()
    for heading in headings
}
_FAMILY_NAMES = tuple(
    sorted(SKILL_TAXONOMY, key=lambda value: (-len(value), value.casefold()))
)
_ALIASES_BY_SKILL: dict[str, tuple[str, ...]] = {}
for _alias, _canonical in {**ALIASES, **EXTENDED_ALIASES}.items():
    if _alias.casefold() != _canonical.casefold():
        _ALIASES_BY_SKILL.setdefault(_canonical, ())
        _ALIASES_BY_SKILL[_canonical] += (_alias,)
_SKILL_NAMES = tuple(
    sorted(_ALIASES_BY_SKILL, key=lambda value: (-len(value), value.casefold()))
)


def _family_pattern(family: str) -> str:
    """Make family labels match spacing variants without matching partial words."""
    return r"\s+".join(re.escape(part) for part in family.split())


def _remove_family_identifiers(text: str) -> str:
    """Hide explicit family clues while retaining the surrounding resume or JD text."""
    for family in _FAMILY_NAMES:
        pattern = _family_pattern(family)
        text = re.sub(
            rf"\b(?:role\s+family|team)\s*:\s*{pattern}\b[ \t]*[;,|]?[ \t]*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            rf"\(\s*{pattern}\s*\)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            rf"\b{pattern}\s+professional\b",
            "professional",
            text,
            flags=re.IGNORECASE,
        )
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _heading(line: str) -> tuple[str | None, str]:
    """Find section boundaries for case changes, removal, and reordering."""
    candidate = re.sub(r"^\s*[-*•▪]\s*", "", line).strip()
    label, separator, content = candidate.partition(":")
    normalized = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
    section = _HEADING_TO_SECTION.get(normalized)
    if section is None and normalized in _EXTRA_HEADINGS:
        section = "other"
    if section is None and not separator:
        normalized = re.sub(r"[^a-z0-9]+", " ", candidate.casefold()).strip()
        section = _HEADING_TO_SECTION.get(normalized)
        if section is None and normalized in _EXTRA_HEADINGS:
            section = "other"
    return section, content.strip() if separator else ""


def _change_layout(text: str, rng: random.Random) -> str:
    """Vary bullets and heading case without changing requirement wording."""
    heading_case = rng.choice(("upper", "lower"))
    output: list[str] = []
    bullet_paragraph: list[str] = []

    def flush_bullets() -> None:
        if bullet_paragraph:
            output.append("; ".join(bullet_paragraph))
            bullet_paragraph.clear()

    for line in text.splitlines():
        bullet = re.match(r"^\s*[-*•▪]\s*(.+?)\s*$", line)
        if bullet:
            bullet_paragraph.append(bullet.group(1))
            continue
        flush_bullets()
        section, inline = _heading(line)
        if section is not None:
            label, separator, _ = line.partition(":")
            heading = label.strip()
            heading = heading.upper() if heading_case == "upper" else heading.lower()
            if separator:
                heading += ":"
            output.append(heading)
            if inline:
                output.append(inline)
        else:
            output.append(line)
    flush_bullets()
    return "\n".join(output)


def _replace_with_aliases(text: str, rng: random.Random) -> str:
    """Use known abbreviations in place of canonical skill names."""
    for canonical in _SKILL_NAMES:
        aliases = _ALIASES_BY_SKILL[canonical]
        alias = rng.choice(aliases)
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(canonical)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        text = pattern.sub(lambda _: alias, text)
    return text


def _append_distractors(text: str, rng: random.Random) -> str:
    """Add unrelated prose to test whether matching relies on meaningful evidence."""
    sentences = rng.sample(_DISTRACTORS, k=3)
    return f"{text.rstrip()}\n\n{' '.join(sentences)}".strip()


def _remove_skills_section(text: str) -> str:
    """Remove only the resume skills block while preserving later sections."""
    output: list[str] = []
    in_skills = False
    for line in text.splitlines():
        section, _ = _heading(line)
        if section is not None:
            in_skills = section == "skills"
        if not in_skills:
            output.append(line)
    return "\n".join(output).strip()


def _shuffle_sections(text: str, rng: random.Random) -> str:
    """Reorder recognized sections while leaving any introductory text at the top."""
    preamble: list[str] = []
    sections: list[list[str]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        section, _ = _heading(line)
        if section is not None:
            current = [line]
            sections.append(current)
        elif current is None:
            preamble.append(line)
        else:
            current.append(line)
    if len(sections) < 2:
        return text
    rng.shuffle(sections)
    chunks = ["\n".join(preamble).strip()] if any(line.strip() for line in preamble) else []
    chunks.extend("\n".join(section).strip() for section in sections)
    return "\n\n".join(chunk for chunk in chunks if chunk)


def perturb_record(
    record: Mapping[str, Any],
    *,
    seed: int,
    operations: Sequence[str] = ALL_PERTURBATIONS,
) -> dict[str, Any]:
    """Keep labels untouched while making a reproducible perturbed text copy."""
    unknown = set(operations) - set(ALL_PERTURBATIONS)
    if unknown:
        raise ValueError(f"Unknown text perturbations: {sorted(unknown)}")
    perturbed = dict(record)
    resume = str(record.get("resume_text", "") or "")
    jd = str(record.get("jd_text", "") or "")
    rng = random.Random(seed)
    for operation in operations:
        if operation == "remove_family":
            resume = _remove_family_identifiers(resume)
            jd = _remove_family_identifiers(jd)
        elif operation == "layout":
            resume = _change_layout(resume, rng)
            jd = _change_layout(jd, rng)
        elif operation == "aliases":
            resume = _replace_with_aliases(resume, rng)
            jd = _replace_with_aliases(jd, rng)
        elif operation == "distractors":
            resume = _append_distractors(resume, rng)
            jd = _append_distractors(jd, rng)
        elif operation == "remove_skills":
            resume = _remove_skills_section(resume)
        elif operation == "shuffle_sections":
            resume = _shuffle_sections(resume, rng)
            jd = _shuffle_sections(jd, rng)
    perturbed["resume_text"] = resume
    perturbed["jd_text"] = jd
    perturbed["is_augmented"] = True
    return perturbed
