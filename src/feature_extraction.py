"""Feature extraction from resume text using configurable skills taxonomy."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.text_preprocessing import clean_text, tokenize
from src.utils import EDUCATION_LEVELS, load_skills_taxonomy

logger = logging.getLogger(__name__)

EXPERIENCE_PATTERNS = [
    r"(\d+)\+?\s*years?\s*(?:of\s*)?(?:experience|exp)",
    r"total\s*experience\s*:\s*(\d+)",
    r"estimated\s*(\d+)\s*years?",
    r"(\d+)\s*years?\s*experience",
]

EDUCATION_PATTERNS = {
    "phd": [r"ph\.?\s*d\.?", r"doctorate", r"doctor of philosophy"],
    "master": [r"master(?:'s)?", r"m\.?\s*s\.?", r"m\.?\s*sc\.?", r"m\.?\s*eng"],
    "bachelor": [r"bachelor(?:'s)?", r"b\.?\s*s\.?", r"b\.?\s*e\.?", r"b\.?\s*tech"],
    "associate": [r"associate", r"a\.?\s*a\.?\s*s", r"a\.?\s*as"],
}

CERTIFICATION_KEYWORDS = [
    "certified", "certification", "certificate", "aws certified",
    "google professional", "tensorflow developer", "comptia", "istqb",
    "nvidia dli", "oracle certified", "scrum master",
]

PROJECT_SECTION_HEADERS = [
    "projects", "personal projects", "academic projects",
    "key projects", "selected projects",
]


@dataclass
class ResumeFeatures:
    """Structured features extracted from a resume."""

    filename: str
    raw_text: str
    cleaned_text: str
    technical_skills: list[str] = field(default_factory=list)
    programming_languages: list[str] = field(default_factory=list)
    frameworks_tools: list[str] = field(default_factory=list)
    education_level: str = "unknown"
    degree: str = ""
    work_experience: list[str] = field(default_factory=list)
    estimated_years_experience: float = 0.0
    certifications: list[str] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)


class FeatureExtractor:
    """Extract structured candidate features from resume text."""

    def __init__(self, skills_path: Optional[Path] = None) -> None:
        taxonomy = load_skills_taxonomy(skills_path)
        self._languages = taxonomy.get("languages", [])
        self._frameworks = taxonomy.get("frameworks", [])
        self._databases = taxonomy.get("databases", [])
        self._tools = taxonomy.get("tools", [])
        self._methodologies = taxonomy.get("methodologies", [])
        self._all_skills = (
            self._languages + self._frameworks + self._databases
            + self._tools + self._methodologies
        )

    def extract(self, filename: str, raw_text: str) -> ResumeFeatures:
        """Extract all features from resume text."""
        cleaned = clean_text(raw_text, remove_stopwords=False)
        cleaned_for_match = clean_text(raw_text, remove_stopwords=True)

        languages = self._match_skills(cleaned, self._languages)
        frameworks = self._match_skills(cleaned, self._frameworks)
        databases = self._match_skills(cleaned, self._databases)
        tools = self._match_skills(cleaned, self._tools)
        methodologies = self._match_skills(cleaned, self._methodologies)

        all_matched = sorted(set(languages + frameworks + databases + tools + methodologies))
        frameworks_tools = sorted(set(frameworks + databases + tools + methodologies))

        education_level, degree = self._extract_education(raw_text)
        years_exp = self._estimate_experience(raw_text, cleaned)
        work_exp = self._extract_work_experience(raw_text)
        certifications = self._extract_certifications(raw_text)
        projects = self._extract_projects(raw_text)
        keywords = self._extract_keywords(cleaned_for_match)

        return ResumeFeatures(
            filename=filename,
            raw_text=raw_text,
            cleaned_text=cleaned,
            technical_skills=all_matched,
            programming_languages=languages,
            frameworks_tools=frameworks_tools,
            education_level=education_level,
            degree=degree,
            work_experience=work_exp,
            estimated_years_experience=years_exp,
            certifications=certifications,
            projects=projects,
            keywords=keywords,
        )

    def _match_skills(self, text: str, skill_patterns: list[str]) -> list[str]:
        """Match skills from taxonomy using regex word-boundary patterns."""
        matched: list[str] = []
        for pattern in skill_patterns:
            regex = rf"\b{pattern}\b"
            if re.search(regex, text, re.IGNORECASE):
                matched.append(pattern.replace("\\", ""))
        return matched

    def _extract_education(self, text: str) -> tuple[str, str]:
        """Detect highest education level and capture degree phrase."""
        text_lower = text.lower()
        detected_level = "unknown"
        degree_phrase = ""

        for level, patterns in EDUCATION_PATTERNS.items():
            for pattern in patterns:
                match = re.search(pattern, text_lower)
                if match:
                    if EDUCATION_LEVELS.get(level, 0) >= EDUCATION_LEVELS.get(detected_level, 0):
                        detected_level = level
                        start = max(0, match.start() - 30)
                        end = min(len(text), match.end() + 80)
                        degree_phrase = text[start:end].strip().split("\n")[0]
                    break

        return detected_level, degree_phrase

    def _estimate_experience(self, raw_text: str, cleaned_text: str) -> float:
        """Estimate years of experience from explicit mentions and role history."""
        years_found: list[float] = []
        combined = raw_text.lower() + " " + cleaned_text

        for pattern in EXPERIENCE_PATTERNS:
            for match in re.finditer(pattern, combined, re.IGNORECASE):
                try:
                    years_found.append(float(match.group(1)))
                except (ValueError, IndexError):
                    continue

        # Infer from date ranges like "2019 - 2022"
        date_ranges = re.findall(
            r"(20\d{2}|19\d{2})\s*[-–—to]+\s*(20\d{2}|19\d{2}|present|current)",
            raw_text.lower(),
        )
        total_span = 0.0
        for start, end in date_ranges:
            start_year = int(start)
            end_year = 2026 if end in ("present", "current") else int(end)
            if end_year >= start_year:
                total_span += end_year - start_year

        if years_found:
            return max(years_found)
        if total_span > 0:
            return float(total_span)
        return 0.0

    def _extract_work_experience(self, text: str) -> list[str]:
        """Extract work experience bullet points or paragraphs."""
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        experience_lines: list[str] = []
        in_experience = False

        for line in lines:
            lower = line.lower()
            if any(kw in lower for kw in ("experience", "employment", "work history")):
                in_experience = True
                continue
            if in_experience and any(
                kw in lower for kw in ("projects", "certifications", "education", "skills")
            ):
                break
            if in_experience and len(line) > 20:
                experience_lines.append(line)

        if not experience_lines:
            experience_lines = [line for line in lines if re.search(r"20\d{2}", line)][:5]
        return experience_lines[:10]

    def _extract_certifications(self, text: str) -> list[str]:
        """Extract certification lines from resume text."""
        certs: list[str] = []
        lines = text.split("\n")
        capture = False

        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()
            if "certification" in lower and len(stripped) < 40:
                capture = True
                continue
            if capture and stripped and not any(
                kw in lower for kw in ("skills", "projects", "education")
            ):
                certs.append(stripped)
            elif capture and any(kw in lower for kw in ("projects", "education", "skills")):
                break

        if not certs:
            for line in lines:
                lower = line.lower()
                if any(kw in lower for kw in CERTIFICATION_KEYWORDS) and len(line.strip()) > 5:
                    certs.append(line.strip())

        return certs[:10]

    def _extract_projects(self, text: str) -> list[str]:
        """Extract project descriptions from resume text."""
        projects: list[str] = []
        lines = text.split("\n")
        capture = False

        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()
            if any(header in lower for header in PROJECT_SECTION_HEADERS):
                capture = True
                continue
            if capture and stripped:
                if any(kw in lower for kw in ("certification", "education", "skills")):
                    break
                if stripped.startswith("-") or stripped.startswith("•"):
                    projects.append(stripped.lstrip("-• ").strip())
                elif len(stripped) > 15:
                    projects.append(stripped)

        return projects[:10]

    def _extract_keywords(self, cleaned_text: str) -> list[str]:
        """Extract top keywords as non-stopword tokens of length >= 3."""
        tokens = tokenize(cleaned_text)
        keywords = [t for t in tokens if len(t) >= 3]
        # Preserve order, remove duplicates
        seen: set[str] = set()
        unique: list[str] = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique.append(kw)
        return unique[:100]
