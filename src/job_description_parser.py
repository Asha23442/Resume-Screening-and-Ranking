"""Job description parsing and requirement extraction."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.feature_extraction import FeatureExtractor
from src.text_preprocessing import clean_text, tokenize

logger = logging.getLogger(__name__)


@dataclass
class JobRequirements:
    """Structured requirements extracted from a job description."""

    raw_text: str
    cleaned_text: str
    required_skills: list[str] = field(default_factory=list)
    programming_languages: list[str] = field(default_factory=list)
    frameworks_tools: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    min_years_experience: float = 0.0
    required_education_level: str = "bachelor"
    required_education_text: str = ""


class JobDescriptionParser:
    """Parse job descriptions and extract hiring requirements."""

    def __init__(self, skills_path: Optional[Path] = None) -> None:
        self._extractor = FeatureExtractor(skills_path)

    def parse_file(self, file_path: Path) -> JobRequirements:
        """Read and parse a job description from a text file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Job description not found: {path}")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        return self.parse_text(text)

    def parse_text(self, text: str) -> JobRequirements:
        """Parse job description text and extract requirements."""
        cleaned = clean_text(text, remove_stopwords=False)
        cleaned_for_keywords = clean_text(text, remove_stopwords=True)

        skills = self._extractor._match_skills(cleaned, self._extractor._all_skills)
        languages = self._extractor._match_skills(cleaned, self._extractor._languages)
        frameworks = self._extractor._match_skills(
            cleaned,
            self._extractor._frameworks + self._extractor._databases + self._extractor._tools,
        )

        min_years = self._extract_min_experience(text)
        edu_level, edu_text = self._extract_education_requirement(text)
        keywords = self._extract_important_keywords(cleaned_for_keywords, skills)

        return JobRequirements(
            raw_text=text,
            cleaned_text=cleaned,
            required_skills=sorted(set(skills)),
            programming_languages=sorted(set(languages)),
            frameworks_tools=sorted(set(frameworks)),
            keywords=keywords,
            min_years_experience=min_years,
            required_education_level=edu_level,
            required_education_text=edu_text,
        )

    def _extract_min_experience(self, text: str) -> float:
        """Extract minimum years of experience from phrases like '5+ years'."""
        patterns = [
            r"(\d+)\+?\s*years?\s*(?:of\s*)?(?:hands-on\s*)?experience",
            r"(\d+)\+?\s*years?\s*(?:of\s*)?(?:relevant\s*)?experience",
            r"minimum\s*(?:of\s*)?(\d+)\s*years?",
        ]
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                return float(match.group(1))
        return 0.0

    def _extract_education_requirement(self, text: str) -> tuple[str, str]:
        """Determine minimum required education level from job description."""
        text_lower = text.lower()
        if re.search(r"ph\.?\s*d|doctorate", text_lower):
            return "phd", "Ph.D. or equivalent"
        if re.search(r"master|m\.?\s*s\.?", text_lower):
            return "master", "Master's degree or equivalent"
        if re.search(r"bachelor|b\.?\s*s\.?", text_lower):
            return "bachelor", "Bachelor's degree or equivalent"
        return "bachelor", "Bachelor's degree or equivalent"

    def _extract_important_keywords(
        self, cleaned_text: str, skills: list[str]
    ) -> list[str]:
        """Combine skill tokens with frequent meaningful job-description keywords."""
        tokens = tokenize(cleaned_text)
        skill_set = {s.lower() for s in skills}
        keywords: list[str] = list(skills)
        seen = set(keywords)

        for token in tokens:
            if len(token) >= 4 and token not in seen and token not in skill_set:
                seen.add(token)
                keywords.append(token)
        return keywords[:80]

    @staticmethod
    def compute_skill_matches(
        candidate_skills: list[str],
        required_skills: list[str],
    ) -> tuple[list[str], list[str], float]:
        """
        Compute matched and missing required skills.

        Returns:
            matched_skills, missing_skills, match_percentage (0-100)
        """
        candidate_set = {s.lower() for s in candidate_skills}
        required_set = [s.lower() for s in required_skills]

        matched = [s for s in required_set if s in candidate_set]
        missing = [s for s in required_set if s not in candidate_set]

        if not required_set:
            return matched, missing, 100.0

        pct = (len(matched) / len(required_set)) * 100.0
        return matched, missing, round(pct, 2)
