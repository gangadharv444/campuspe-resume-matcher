"""Normalize resumes and job descriptions while preserving unstated information."""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import TypeAlias

from src.skills_taxonomy import (
    ALIASES,
    EXTENDED_ALIASES,
    EXTENDED_SKILLS,
    SKILL_TAXONOMY,
)


LOGGER = logging.getLogger(__name__)
SectionMap: TypeAlias = dict[str, str | None]
SkillSet: TypeAlias = set[str]

SECTION_HEADINGS: dict[str, tuple[str, ...]] = {
    "education": (
        "education", "academic background", "academic history", "qualifications",
        "education and training", "credentials",
    ),
    "experience": (
        "experience", "work experience", "professional experience", "career history",
        "employment", "employment history", "work history", "professional background",
        "selected experience",
    ),
    "skills": (
        "skills", "core skills", "technical skills", "technical toolkit",
        "areas of expertise", "tools and methods", "competencies", "skills and abilities",
    ),
    "projects": (
        "projects", "project highlights", "selected work", "portfolio",
        "project experience",
    ),
}
_HEADING_LOOKUP = {
    re.sub(r"[^a-z0-9]+", " ", heading.casefold()).strip(): section
    for section, headings in SECTION_HEADINGS.items()
    for heading in headings
}
_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
    "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12,
    "december": 12,
}
_MONTH_PATTERN = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE_RANGE = re.compile(
    rf"(?:(?P<start_month>{_MONTH_PATTERN})\s+)?"
    r"(?P<start_year>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    rf"(?:(?P<end_month>{_MONTH_PATTERN})\s+)?"
    r"(?P<end_year>(?:19|20)\d{2}|present|current|now)\b",
    re.IGNORECASE,
)
_EXPLICIT_YEARS = re.compile(
    r"\b(?P<low>\d{1,2}(?:\.\d+)?)\s*(?:-|to)\s*"
    r"(?P<high>\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"
    r"|\b(?P<years>\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_MIN_YEARS = re.compile(
    r"\b(?:at\s+least|minimum(?:\s+of)?|no\s+less\s+than)\s*"
    r"(?P<years>\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"
    r"|\b(?P<range_low>\d{1,2}(?:\.\d+)?)\s*(?:-|to)\s*"
    r"\d{1,2}(?:\.\d+)?\s*(?:years?|yrs?)\b"
    r"|\b(?P<labeled>\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)"
    r"(?:\s+of\s+(?:relevant\s+)?experience)?\b",
    re.IGNORECASE,
)
_DEGREE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("phd", re.compile(r"\b(?:ph\.?\s*d\.?|doctor(?:al|ate)(?:\s+degree)?)\b", re.IGNORECASE)),
    ("master", re.compile(
        r"\b(?:master(?:'s)?|M\.?\s*S\.?|M\.?\s*A\.?|M\.?\s*Tech\.?|M\.?\s*E\.?|"
        r"MCA|M\.?\s*Sc\.?|MBA|M\.?\s*Com\.?|MEng)(?:\s+degree)?\b",
        re.IGNORECASE,
    )),
    ("bachelor", re.compile(
        r"\b(?:bachelor(?:'s)?|B\.?\s*S\.?|B\.?\s*A\.?|B\.?\s*Tech\.?|B\.?\s*E\.?|"
        r"BCA|B\.?\s*Sc\.?|B\.?\s*Com\.?|BBA|BEng)(?:\s+degree)?\b",
        re.IGNORECASE,
    )),
    ("diploma", re.compile(
        r"\b(?:diploma|polytechnic|associate(?:'s)?\s+degree|"
        r"bootcamp certificate|certificate program)\b",
        re.IGNORECASE,
    )),
)
_IN_PROGRESS_EDUCATION = re.compile(
    r"\b(?:pursuing|final[- ]year|currently studying|currently enrolled|"
    r"in progress|expected(?:\s+to graduate|\s+graduation)?|graduating)\b",
    re.IGNORECASE,
)
_NO_DEGREE = re.compile(
    r"\b(?:no degree(?: required)?|no formal (?:education|degree)|"
    r"degree not required|no specific degree|high school only|non[- ]degree)\b",
    re.IGNORECASE,
)
_NO_SKILLS = re.compile(r"\bno (?:preferred |mandatory |required )?skills\b", re.IGNORECASE)
_PREFERRED_MARKER = re.compile(
    r"\b(?:preferred|nice to have|bonus|desired|a plus|is a plus|would be helpful)\b",
    re.IGNORECASE,
)
_MANDATORY_MARKER = re.compile(
    r"\b(?:require(?:s|d|ment|ments)?|must(?:[- ]have)?|mandatory|core requirements?|"
    r"minimum requirements?|minimum qualifications?|requirements?|demonstrate)\b",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^\s*(?:[-*•▪]\s*|\d+[.)]\s*)")


def clean_text(text: str | None) -> str:
    """Keep useful layout boundaries while removing encoding and spacing noise."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", html.unescape(text))
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    lines = []
    for line in normalized.split("\n"):
        line = "".join(character for character in line if character == "\t" or unicodedata.category(character) != "Cc")
        lines.append(re.sub(r"[ \t]+", " ", line).strip())
    return "\n".join(lines).strip()


def _heading_parts(line: str) -> tuple[str | None, str]:
    """Recognize common heading labels without consuming their inline content."""
    candidate = _BULLET.sub("", line).strip()
    label, separator, remainder = candidate.partition(":")
    normalized = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
    section = _HEADING_LOOKUP.get(normalized)
    if section:
        return section, remainder.strip() if separator else ""
    normalized_full = re.sub(r"[^a-z0-9]+", " ", candidate.casefold()).strip()
    return _HEADING_LOOKUP.get(normalized_full), ""


def split_resume_sections(text: str | None) -> SectionMap:
    """Keep extracted evidence in its section so missing sections remain visible."""
    sections: SectionMap = {section: None for section in SECTION_HEADINGS}
    collected: dict[str, list[str]] = defaultdict(list)
    current: str | None = None
    for line in clean_text(text).splitlines():
        section, inline_content = _heading_parts(line)
        if section:
            current = section
            if inline_content:
                collected[current].append(inline_content)
        elif current and line.strip():
            collected[current].append(_BULLET.sub("", line).strip())
    for section, lines in collected.items():
        content = clean_text("\n".join(lines))
        if content:
            sections[section] = content
    return sections


def _normalize_match_text(text: str) -> str:
    """Normalize punctuation consistently for skill aliases and fuzzy candidates."""
    return " ".join(re.sub(r"[^a-z0-9+#]+", " ", text.casefold()).split())


def _skill_variants() -> dict[str, str]:
    """Map all canonical names and aliases to their canonical taxonomy entry."""
    variants = {
        _normalize_match_text(skill): skill
        for categories in SKILL_TAXONOMY.values()
        for skills in categories.values()
        for skill in skills
    }
    variants.update(
        {
            _normalize_match_text(skill): skill
            for skills in EXTENDED_SKILLS.values()
            for skill in skills
        }
    )
    variants.update(
        {_normalize_match_text(alias): canonical for alias, canonical in ALIASES.items()}
    )
    variants.update(
        {
            _normalize_match_text(alias): canonical
            for alias, canonical in EXTENDED_ALIASES.items()
        }
    )
    return variants


_SKILL_VARIANTS = _skill_variants()


def _compile_skill_pattern(variant: str, canonical: str) -> tuple[str, str, re.Pattern[str]]:
    """Prevent short aliases from matching dotted suffixes such as Express.js."""
    left_boundary = r"(?<![a-z0-9.])" if variant in {"js", "ts"} else r"(?<![a-z0-9])"
    pattern_text = r"[\s./_-]+".join(re.escape(part) for part in variant.split())
    pattern = re.compile(rf"{left_boundary}{pattern_text}(?![a-z0-9])", re.IGNORECASE)
    return variant, canonical, pattern


def _is_nested_skill(candidate: str, matches: set[str]) -> bool:
    """Avoid counting a shorter skill solely because a compound skill contains it."""
    candidate_text = f" {_normalize_match_text(candidate)} "
    candidate_words = len(candidate_text.split())
    return any(
        existing != candidate
        and len(existing.split()) > candidate_words
        and candidate_text in f" {_normalize_match_text(existing)} "
        for existing in matches
    )


_SKILL_PATTERNS = tuple(
    _compile_skill_pattern(variant, canonical)
    for variant, canonical in sorted(
        _SKILL_VARIANTS.items(),
        key=lambda item: (-len(item[0]), item[0]),
    )
)
_FUZZY_CHOICES: dict[int, tuple[str, ...]] = {}
for _variant in _SKILL_VARIANTS:
    _word_count = len(_variant.split())
    _FUZZY_CHOICES[_word_count] = tuple(
        sorted(
            set(_FUZZY_CHOICES.get(_word_count, ())) | {_variant},
        )
    )
_MAX_SKILL_WORDS = max(_FUZZY_CHOICES)


@lru_cache(maxsize=8192)
def _extract_skills_cached(text: str, threshold: int) -> tuple[str, ...]:
    """Cache repeated resume and job parsing across the many pair combinations."""
    cleaned = clean_text(text)
    matches = [
        (match.start(), match.end(), canonical)
        for _, canonical, pattern in _SKILL_PATTERNS
        for match in pattern.finditer(cleaned)
    ]
    found = {
        canonical
        for start, end, canonical in matches
        if not any(
            other_start <= start
            and end <= other_end
            and other_end - other_start > end - start
            and other_canonical != canonical
            for other_start, other_end, other_canonical in matches
        )
    }
    word_matches = list(re.finditer(r"[a-z0-9]+(?:[+#]+)?", cleaned, re.IGNORECASE))
    tokens = [_normalize_match_text(match.group()) for match in word_matches]
    if tokens:
        try:
            from rapidfuzz import fuzz, process
        except ImportError as error:
            raise RuntimeError(
                "Skill fuzzy matching requires rapidfuzz; install requirements.txt."
            ) from error
        for size in range(1, min(_MAX_SKILL_WORDS, len(tokens)) + 1):
            choices = _FUZZY_CHOICES.get(size, ())
            if not choices:
                continue
            for start in range(len(tokens) - size + 1):
                source_start = word_matches[start].start()
                source_end = word_matches[start + size - 1].end()
                if any(
                    source_start < match_end and source_end > match_start
                    for match_start, match_end, _ in matches
                ):
                    continue
                phrase = " ".join(tokens[start : start + size])
                if len(phrase) < 4:
                    continue
                match = process.extractOne(
                    phrase,
                    choices,
                    scorer=fuzz.ratio,
                    score_cutoff=threshold,
                )
                if match:
                    canonical = _SKILL_VARIANTS[match[0]]
                    if not _is_nested_skill(canonical, found):
                        found.add(canonical)
    return tuple(sorted(found, key=str.casefold))


def extract_skills(text: str | None, fuzzy_threshold: int = 90) -> tuple[SkillSet, bool]:
    """Return canonical skill evidence and flag when none could be extracted."""
    if not 0 <= fuzzy_threshold <= 100:
        raise ValueError("fuzzy_threshold must be between 0 and 100.")
    if not text:
        return set(), True
    skills = set(_extract_skills_cached(text, fuzzy_threshold))
    return skills, not bool(skills)


def _month_number(month: str | None, default: int) -> int:
    """Convert date-range month labels into calendar offsets."""
    return _MONTHS.get(month.casefold(), default) if month else default


def _date_range_years(text: str) -> float | None:
    """Estimate non-overlapping employment time from stated date ranges."""
    current = date.today()
    intervals: list[tuple[int, int]] = []
    for match in _DATE_RANGE.finditer(text):
        start_year = int(match.group("start_year"))
        end_raw = match.group("end_year")
        end_year = current.year if end_raw.casefold() in {"present", "current", "now"} else int(end_raw)
        if start_year > current.year or end_year < start_year or end_year > current.year:
            continue
        start_month = _month_number(match.group("start_month"), 1)
        end_month = (
            current.month
            if end_raw.casefold() in {"present", "current", "now"} and not match.group("end_month")
            else _month_number(match.group("end_month"), 12)
        )
        start_offset = start_year * 12 + start_month - 1
        end_offset = end_year * 12 + end_month
        if not match.group("start_month") and not match.group("end_month") and end_raw.isdigit():
            end_offset = end_year * 12
            start_offset = start_year * 12
        if end_offset > start_offset:
            intervals.append((start_offset, end_offset))
    if not intervals:
        return None

    intervals.sort()
    total_months = 0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total_months += end - start
            start, end = next_start, next_end
    total_months += end - start
    return round(total_months / 12, 1)


def extract_years_of_experience(text: str | None) -> tuple[float | None, bool]:
    """Use explicit durations or work-date ranges and preserve unknown experience."""
    cleaned = clean_text(text)
    if not cleaned:
        return None, True
    sections = split_resume_sections(cleaned)
    experience_text = sections["experience"] or cleaned
    explicit: list[float] = []
    for match in _EXPLICIT_YEARS.finditer(experience_text):
        if match.group("low") and match.group("high"):
            explicit.append((float(match.group("low")) + float(match.group("high"))) / 2)
        else:
            value = match.group("years") or match.group("low")
            if value:
                explicit.append(float(value))
    date_years = _date_range_years(experience_text)
    estimates = explicit + ([date_years] if date_years is not None else [])
    if not estimates:
        return None, True
    return round(max(estimates), 1), False


def extract_education_level(text: str | None) -> tuple[str | None, bool]:
    """Return the highest stated education level without treating silence as none."""
    level, not_stated, _ = extract_education_details(text)
    return level, not_stated


def extract_education_details(text: str | None) -> tuple[str | None, bool, bool]:
    """Keep degree level and study progress separate for fair qualification checks."""
    cleaned = clean_text(text)
    if not cleaned:
        return None, True, False

    education_text = split_resume_sections(cleaned)["education"] or cleaned
    if _NO_DEGREE.search(education_text):
        return "none", False, False
    level = next(
        (name for name, pattern in _DEGREE_PATTERNS if pattern.search(education_text)),
        None,
    )
    if level is None:
        return None, True, False

    in_progress = bool(_IN_PROGRESS_EDUCATION.search(education_text))
    if not in_progress:
        years = [int(year) for year in re.findall(r"\b20\d{2}\b", education_text)]
        in_progress = any(year >= date.today().year for year in years)
    return level, False, in_progress


_ROLE_FAMILY_TITLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("finance and accounting", re.compile(
        r"\b(?:finance|financial|account(?:ant|ing)|auditor|bookkeeper|taxation)\b",
        re.IGNORECASE,
    )),
    ("human resources", re.compile(
        r"\b(?:human resources|hr|recruit(?:er|ing|ment)|talent acquisition|"
        r"people operations)\b",
        re.IGNORECASE,
    )),
    ("sales", re.compile(
        r"\b(?:sales|account executive|business development|sales development|"
        r"sdr|bdr|customer success)\b",
        re.IGNORECASE,
    )),
    ("marketing", re.compile(
        r"\b(?:marketing|seo|sem|brand|campaign|growth|content strategist|"
        r"digital advertising)\b",
        re.IGNORECASE,
    )),
    ("design", re.compile(
        r"\b(?:designer|design|graphic|visual|ux|ui|user experience|user interface)\b",
        re.IGNORECASE,
    )),
    ("operations", re.compile(
        r"\b(?:operations|operational|supply chain|logistics|procurement|"
        r"warehouse|process analyst)\b",
        re.IGNORECASE,
    )),
    ("DevOps and cloud", re.compile(
        r"\b(?:devops|cloud|site reliability|sre|platform|infrastructure|"
        r"systems? administrator|network engineer)\b",
        re.IGNORECASE,
    )),
    ("web and frontend", re.compile(
        r"\b(?:front[ -]?end|web developer|web engineer|ui developer|"
        r"react developer)\b",
        re.IGNORECASE,
    )),
    ("data and machine learning", re.compile(
        r"\b(?:data|analyst|analytics|machine learning|ml|ai|"
        r"business intelligence|statistician)\b",
        re.IGNORECASE,
    )),
    ("software development", re.compile(
        r"\b(?:software|developer|programmer|backend engineer|"
        r"full[ -]?stack|application engineer|engineer)\b",
        re.IGNORECASE,
    )),
)


def _explicit_role_family(text: str) -> str | None:
    """Keep authored family labels authoritative before inferring from role language."""
    matches = [
        (match.start(), -len(family), family)
        for family in SKILL_TAXONOMY
        if (
            match := re.search(
                rf"(?<![a-z0-9]){re.escape(family)}(?![a-z0-9])",
                text,
                re.IGNORECASE,
            )
        )
    ]
    return min(matches)[2] if matches else None


def _role_family_from_title(title: str | None) -> str | None:
    """Use title language to distinguish similar skill sets before fallback voting."""
    if not title:
        return None
    for family, pattern in _ROLE_FAMILY_TITLE_PATTERNS:
        if pattern.search(title):
            return family
    return None


def _family_for_skills(skills: set[str]) -> str | None:
    """Infer a unique family only when its taxonomy skills have the strongest vote."""
    family_skills = {
        family: {
            skill
            for category_skills in category_map.values()
            for skill in category_skills
        }
        for family, category_map in SKILL_TAXONOMY.items()
    }
    for family, extended_skills in EXTENDED_SKILLS.items():
        family_skills.setdefault(family, set()).update(extended_skills)
    family_counts = {
        family: len(skills & known_skills)
        for family, known_skills in family_skills.items()
    }
    highest = max(family_counts.values(), default=0)
    winners = [
        family for family, count in family_counts.items()
        if count == highest and count > 0
    ]
    return winners[0] if len(winners) == 1 else None


def extract_role_family(
    text: str | None,
    *,
    job_description: bool = False,
) -> tuple[str | None, bool]:
    """Prefer authored labels, then infer a role from its headline and relevant skills."""
    cleaned = clean_text(text)
    if not cleaned:
        return None, True
    transition = re.search(
        r"\b(?:transitioning|switching|moving)\s+from\s+.+?\s+into\s+([^;,.]+)",
        cleaned,
        re.IGNORECASE,
    )
    if transition:
        destination = transition.group(1)
        family = _explicit_role_family(destination) or _role_family_from_title(destination)
        if family:
            return family, False

    if not transition:
        family = _explicit_role_family(cleaned)
        if family:
            return family, False

    title, _ = extract_title(cleaned, job_description=job_description)
    family = _role_family_from_title(title)
    if family:
        return family, False

    if job_description:
        skills, _, _, _ = _jd_skill_sets(cleaned)
    else:
        skills, skills_missing = extract_skills(cleaned)
        if skills_missing:
            return None, True
    family = _family_for_skills(skills)
    return (family, False) if family else (None, True)


def extract_title(text: str | None, *, job_description: bool = False) -> tuple[str | None, bool]:
    """Extract a concise headline for an explainable title-overlap feature."""
    lines = [line.strip() for line in clean_text(text).splitlines() if line.strip()]
    if not lines:
        return None, True
    if job_description:
        first = ""
        metadata = re.compile(
            r"^(?:role family|seniority|minimum experience|required skills|"
            r"preferred skills|must have|nice to have|education|experience)\s*:",
            re.IGNORECASE,
        )
        for line in lines:
            hiring_match = re.search(
                r"\b(?:hiring|seeking)\s+(?:a|an)?\s*(.+)",
                line,
                re.IGNORECASE,
            )
            if hiring_match:
                first = hiring_match.group(1).split("(", 1)[0].split("|", 1)[0].strip()
                break
            if re.match(r"^position\s*[—:-]", line, re.IGNORECASE):
                first = re.sub(r"^position\s*[—:-]\s*", "", line, flags=re.IGNORECASE)
                first = first.split("|", 1)[0].strip()
                break
            if not metadata.match(line):
                first = line.split("|", 1)[0].strip()
                break
    else:
        first = ""
        generic_headings = re.compile(
            r"^(?:profile|summary|professional summary|about me|career objective)$",
            re.IGNORECASE,
        )
        for line in lines:
            if _heading_parts(line)[0] or generic_headings.fullmatch(line):
                continue
            first = line
            break
        first = first.split(".", 1)[0]
    title = re.sub(r"\s+", " ", first).strip(" .|—-")
    return (title, False) if title else (None, True)


def _minimum_experience(text: str) -> tuple[float | None, bool]:
    """Read only explicitly stated minimum experience requirements."""
    candidates: list[float] = []
    for fragment in re.split(r"[\n.!?;]+", clean_text(text)):
        if _PREFERRED_MARKER.search(fragment) and not re.search(
            r"\b(?:minimum|at least|required)\b", fragment, re.IGNORECASE
        ):
            continue
        match = _MIN_YEARS.search(fragment)
        if match:
            value = match.group("years") or match.group("range_low") or match.group("labeled")
            if value:
                candidates.append(float(value))
    if not candidates:
        return None, True
    return min(candidates), False


def _required_degree(text: str) -> tuple[str | None, bool]:
    """Ignore preferred degrees and retain explicit no-degree requirements."""
    fragments = re.split(
        r"[\n!?;]+|(?<=[a-z0-9])\.(?=\s+[A-Z])",
        clean_text(text),
    )
    requirements_heading = False
    found_required_context = False
    for raw_fragment in fragments:
        fragment = _BULLET.sub("", raw_fragment).strip()
        if not fragment:
            continue
        normalized = re.sub(r"[^a-z0-9]+", " ", fragment.casefold()).strip()
        if re.fullmatch(r"(?:minimum )?(?:requirements?|qualifications?)", normalized):
            requirements_heading = True
            continue
        if re.match(r"(?:preferred|nice to have|bonus)\b", fragment, re.IGNORECASE):
            requirements_heading = False
            continue

        degree_mentioned = any(pattern.search(fragment) for _, pattern in _DEGREE_PATTERNS)
        if _PREFERRED_MARKER.search(fragment):
            continue
        has_bullet = bool(_BULLET.match(raw_fragment))
        has_requirement = bool(
            re.search(r"\b(?:required|must|minimum|requirement)\b", fragment, re.IGNORECASE)
            or re.match(r"education\s*:", fragment, re.IGNORECASE)
            or (has_bullet and degree_mentioned)
            or (requirements_heading and degree_mentioned)
            or (_IN_PROGRESS_EDUCATION.search(fragment) and degree_mentioned)
        )
        if not has_requirement:
            continue
        found_required_context = True
        if _NO_DEGREE.search(fragment):
            return None, False
        for level, pattern in _DEGREE_PATTERNS:
            if pattern.search(fragment):
                return level, False
    return None, not found_required_context


def _exclude_skills_inside_open_terms(skills: SkillSet, fragment: str) -> SkillSet:
    """Avoid treating a known word inside an unknown compound requirement as its match."""
    open_terms = _open_terms_from_fragment(fragment)
    return {
        skill
        for skill in skills
        if not any(
            _normalize_match_text(skill) != _normalize_match_text(term)
            and f" {_normalize_match_text(skill)} "
            in f" {_normalize_match_text(term)} "
            for term in open_terms
        )
    }


def _jd_skill_sets(text: str) -> tuple[SkillSet, bool, SkillSet, bool]:
    """Separate skill evidence by requirement language instead of position alone."""
    mandatory: SkillSet = set()
    preferred: SkillSet = set()
    mandatory_marked = False
    preferred_marked = False
    context: str | None = None
    fragments = re.split(r"\n+|(?<=[.!?])\s+", clean_text(text))
    for fragment in fragments:
        fragment = _BULLET.sub("", fragment).strip()
        if not fragment:
            continue
        normalized = re.sub(r"[^a-z0-9]+", " ", fragment.casefold()).strip()
        if normalized in {
            "must have", "must haves", "required", "requirements", "required skills",
            "required qualifications", "qualifications", "minimum qualifications",
            "mandatory skills",
        }:
            context = "mandatory"
            mandatory_marked = True
            continue
        if normalized in {"preferred", "preferred skills", "nice to have", "bonus skills"}:
            context = "preferred"
            preferred_marked = True
            continue

        explicit_preferred = bool(_PREFERRED_MARKER.search(fragment))
        explicit_mandatory = bool(_MANDATORY_MARKER.search(fragment))
        if explicit_preferred:
            preferred_marked = True
            context = None
            skills, _ = extract_skills(fragment)
            preferred.update(_exclude_skills_inside_open_terms(skills, fragment))
        elif explicit_mandatory or _NO_SKILLS.search(fragment):
            mandatory_marked = True
            context = None
            skills, _ = extract_skills(fragment)
            mandatory.update(_exclude_skills_inside_open_terms(skills, fragment))
        elif context:
            skills, _ = extract_skills(fragment)
            skills = _exclude_skills_inside_open_terms(skills, fragment)
            if context == "mandatory":
                mandatory.update(skills)
            else:
                preferred.update(skills)
    return mandatory, not mandatory_marked, preferred, not preferred_marked


_OPEN_TERM_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "bachelor", "bachelors",
    "by", "candidate", "communication", "degree", "education", "excellent", "field",
    "experience", "familiarity", "for", "good", "have", "in", "is", "it",
    "knowledge", "management", "master", "masters", "must", "of",
    "on", "or", "phd", "plus", "preferred", "proficiency", "qualification",
    "qualifications", "requirement", "requirements", "required", "skills",
    "related", "s", "strong", "team", "the", "to", "with", "work", "year",
    "years", "ability",
}
_OPEN_TERM_FILLERS = (
    r"proficiency\s+in",
    r"experience\s+(?:with|in)",
    r"knowledge\s+of",
    r"familiarity\s+with",
    r"hands?[- ]on(?:\s+experience)?(?:\s+with)?",
    r"currently\s+pursuing",
    r"we\s+require",
    r"must\s+have",
    r"proficient\s+in",
    r"requirements?(?:\s+include)?",
    r"required(?:\s+skills?)?",
    r"preferred(?:\s+skills?)?",
    r"strong",
    r"currently\s+studying",
)


def _open_terms_from_fragment(fragment: str) -> set[str]:
    """Keep unknown requirement phrases concise enough for literal and fuzzy matching."""
    terms: set[str] = set()
    pieces = re.split(r",|;|&|/|\b(?:and/or|and|or)\b", fragment, flags=re.IGNORECASE)
    for piece in pieces:
        candidate = piece.strip(" :.-")
        for filler in _OPEN_TERM_FILLERS:
            candidate = re.sub(
                rf"^\s*{filler}\b\s*",
                "",
                candidate,
                flags=re.IGNORECASE,
            )
        candidate = re.sub(
            r"\s+(?:is\s+)?(?:required|mandatory|preferred|desired|"
            r"must(?:\s+be)?(?:\s+used)?|should(?:\s+be)?(?:\s+used)?)\b.*$",
            "",
            candidate,
            flags=re.IGNORECASE,
        )
        words = [
            word.casefold()
            for word in re.findall(r"[a-z0-9+#]+", candidate, re.IGNORECASE)
            if word.casefold() not in _OPEN_TERM_STOPWORDS
        ]
        if not 1 <= len(words) <= 3:
            continue
        normalized_term = " ".join(words)
        if normalized_term in _SKILL_VARIANTS:
            continue
        terms.add(" ".join(word.capitalize() for word in words))
    return terms


def _jd_open_terms(text: str) -> tuple[SkillSet, SkillSet]:
    """Extract unknown terms only from stated mandatory or preferred criteria."""
    mandatory: SkillSet = set()
    preferred: SkillSet = set()
    context: str | None = None
    heading_types = {
        "must have": "mandatory",
        "must haves": "mandatory",
        "required": "mandatory",
        "requirements": "mandatory",
        "requirement": "mandatory",
        "required skills": "mandatory",
        "required qualifications": "mandatory",
        "qualifications": "mandatory",
        "minimum qualifications": "mandatory",
        "mandatory skills": "mandatory",
        "preferred": "preferred",
        "preferred skills": "preferred",
        "nice to have": "preferred",
        "bonus skills": "preferred",
    }
    fragments = re.split(r"\n+|(?<=[.!?])\s+", clean_text(text))
    for raw_fragment in fragments:
        is_bullet = bool(_BULLET.match(raw_fragment))
        fragment = _BULLET.sub("", raw_fragment).strip()
        if not fragment:
            continue
        label, separator, remainder = fragment.partition(":")
        normalized_label = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
        if normalized_label in heading_types:
            context = heading_types[normalized_label]
            fragment = remainder.strip() if separator else ""
            if not fragment:
                continue
        normalized = re.sub(r"[^a-z0-9]+", " ", fragment.casefold()).strip()
        if normalized in heading_types:
            context = heading_types[normalized]
            continue

        if _PREFERRED_MARKER.search(fragment):
            requirement_type = "preferred"
            context = None
        elif _MANDATORY_MARKER.search(fragment):
            requirement_type = "mandatory"
            context = None
        elif is_bullet and context:
            requirement_type = context
        elif context:
            requirement_type = context
        else:
            continue
        education_context = re.search(
            r"\b(?:degree|education|bachelor|master|phd|diploma|pursuing|enrolled|"
            r"B\.?\s*(?:Tech|Sc)|BCA|BBA|B\.?\s*Com|M\.?\s*(?:Tech|Sc)|"
            r"MCA|MBA|M\.?\s*Com|B\.?\s*E\.?\s+(?:in|degree|of))\b",
            fragment,
            re.IGNORECASE,
        )
        if education_context and any(
            pattern.search(fragment) for _, pattern in _DEGREE_PATTERNS
        ):
            continue
        terms = _open_terms_from_fragment(fragment)
        if requirement_type == "mandatory":
            mandatory.update(terms)
        else:
            preferred.update(terms)
    return mandatory, preferred


def match_open_terms(resume_text: str | None, terms: set[str] | frozenset[str]) -> SkillSet:
    """Match open-vocabulary terms without converting an unstated skill into a hard mismatch."""
    if not resume_text or not terms:
        return set()
    normalized_resume = _normalize_match_text(clean_text(resume_text))
    resume_words = normalized_resume.split()
    resume_phrases = {
        " ".join(resume_words[start : start + size])
        for size in range(1, min(3, len(resume_words)) + 1)
        for start in range(len(resume_words) - size + 1)
    }
    matched: SkillSet = set()
    fuzzy_terms: list[tuple[str, str]] = []
    for term in terms:
        normalized_term = _normalize_match_text(term)
        if re.search(
            rf"(?<![a-z0-9]){re.escape(normalized_term)}(?![a-z0-9])",
            normalized_resume,
        ):
            matched.add(term)
        elif len(normalized_term) >= 5:
            fuzzy_terms.append((term, normalized_term))
    if fuzzy_terms and resume_phrases:
        try:
            from rapidfuzz import fuzz
        except ImportError as error:
            raise RuntimeError(
                "Open-vocabulary matching requires rapidfuzz; install requirements.txt."
            ) from error
        for term, normalized_term in fuzzy_terms:
            if any(
                fuzz.ratio(normalized_term, phrase) >= 92
                for phrase in resume_phrases
            ):
                matched.add(term)
    return matched


@dataclass(frozen=True)
class JobRequirements:
    """Parsed JD values with explicit flags for fields the posting omits."""

    mandatory_skills: frozenset[str]
    mandatory_skills_not_stated: bool
    mandatory_skill_alternatives: tuple[frozenset[str], ...]
    preferred_skills: frozenset[str]
    preferred_skills_not_stated: bool
    open_terms_mandatory: frozenset[str]
    open_terms_preferred: frozenset[str]
    min_experience_years: float | None
    min_experience_not_stated: bool
    required_degree: str | None
    required_degree_not_stated: bool
    role_family: str | None
    role_family_not_stated: bool
    title: str | None
    title_not_stated: bool


def _mandatory_skill_alternatives(
    text: str,
    mandatory_skills: set[str],
) -> tuple[frozenset[str], ...]:
    """Keep explicit “A or B” requirements as one choice rather than two gaps."""
    groups = []
    context: str | None = None
    heading_types = {
        "must have": "mandatory",
        "must haves": "mandatory",
        "required": "mandatory",
        "requirements": "mandatory",
        "required skills": "mandatory",
        "required qualifications": "mandatory",
        "qualifications": "mandatory",
        "minimum qualifications": "mandatory",
        "mandatory skills": "mandatory",
        "preferred": "preferred",
        "preferred skills": "preferred",
        "nice to have": "preferred",
        "bonus skills": "preferred",
    }
    fragments = re.split(r"\n+|(?<=[.!?])\s+", clean_text(text))
    for raw_fragment in fragments:
        is_bullet = bool(_BULLET.match(raw_fragment))
        fragment = _BULLET.sub("", raw_fragment).strip()
        label, separator, remainder = fragment.partition(":")
        normalized_label = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
        if normalized_label in heading_types:
            context = heading_types[normalized_label]
            fragment = remainder.strip() if separator else ""
        if not fragment:
            continue
        if _PREFERRED_MARKER.search(fragment):
            context = None
            continue
        mandatory_context = bool(_MANDATORY_MARKER.search(fragment)) or (
            is_bullet and context == "mandatory"
        ) or context == "mandatory"
        if not mandatory_context:
            continue
        alternatives = re.split(r"\bor\b", fragment, maxsplit=1, flags=re.IGNORECASE)
        if len(alternatives) != 2:
            continue
        left, _ = extract_skills(alternatives[0])
        right, _ = extract_skills(alternatives[1])
        left.intersection_update(mandatory_skills)
        right.intersection_update(mandatory_skills)
        if left and right:
            groups.append(frozenset(left | right))
    return tuple(groups)


def parse_job_description(text: str | None) -> JobRequirements:
    """Parse requirements independently so absent criteria are not mismatches."""
    cleaned = clean_text(text)
    mandatory, mandatory_missing, preferred, preferred_missing = _jd_skill_sets(cleaned)
    open_mandatory, open_preferred = _jd_open_terms(cleaned)
    min_years, min_years_missing = _minimum_experience(cleaned)
    degree, degree_missing = _required_degree(cleaned)
    family, family_missing = extract_role_family(cleaned, job_description=True)
    title, title_missing = extract_title(cleaned, job_description=True)
    return JobRequirements(
        mandatory_skills=frozenset(mandatory),
        mandatory_skills_not_stated=mandatory_missing,
        mandatory_skill_alternatives=_mandatory_skill_alternatives(cleaned, mandatory),
        preferred_skills=frozenset(preferred),
        preferred_skills_not_stated=preferred_missing,
        open_terms_mandatory=frozenset(open_mandatory),
        open_terms_preferred=frozenset(open_preferred),
        min_experience_years=min_years,
        min_experience_not_stated=min_years_missing,
        required_degree=degree,
        required_degree_not_stated=degree_missing,
        role_family=family,
        role_family_not_stated=family_missing,
        title=title,
        title_not_stated=title_missing,
    )


def extract_pdf_text(path: str | Path) -> tuple[str | None, bool]:
    """Return extractable PDF text and log parse failures instead of crashing."""
    try:
        import pdfplumber
        from pdfplumber.utils.exceptions import PdfminerException
        from pdfminer.pdfparser import PDFException
    except ImportError as error:
        LOGGER.warning("PDF parsing unavailable for %s: %s", path, error)
        return None, True

    try:
        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
    except (OSError, ValueError, PDFException, PdfminerException) as error:
        LOGGER.warning("Could not extract PDF text from %s: %s", path, error)
        return None, True

    text = clean_text("\n\n".join(pages))
    if not text:
        LOGGER.warning("PDF contains no extractable text: %s", path)
        return None, True
    return text, False
