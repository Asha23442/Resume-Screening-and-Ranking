"""Feature engineering for machine learning ranking models."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.feature_extraction import ResumeFeatures
from src.job_description_parser import JobDescriptionParser, JobRequirements
from src.utils import EDUCATION_LEVELS, normalize_to_unit_range

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "tfidf_similarity",
    "semantic_similarity",
    "skill_match_percentage",
    "matched_skills_count",
    "missing_skills_count",
    "experience_match_score",
    "education_match_score",
    "keyword_overlap_score",
    "certification_relevance_score",
    "project_relevance_score",
]


class FeatureEngineer:
    """Build numerical feature matrices for ML training and inference."""

    def __init__(self) -> None:
        self._job_parser = JobDescriptionParser()

    def build_feature_matrix(
        self,
        resume_features: list[ResumeFeatures],
        job_requirements: JobRequirements,
        tfidf_scores: list[float],
        semantic_scores: list[float],
    ) -> pd.DataFrame:
        """Create a feature DataFrame for all candidates."""
        rows: list[dict[str, float | str | list[str]]] = []

        for idx, features in enumerate(resume_features):
            row = self._compute_row_features(
                features,
                job_requirements,
                tfidf_scores[idx] if idx < len(tfidf_scores) else 0.0,
                semantic_scores[idx] if idx < len(semantic_scores) else 0.0,
            )
            row["filename"] = features.filename
            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def _compute_row_features(
        self,
        features: ResumeFeatures,
        job: JobRequirements,
        tfidf_score: float,
        semantic_score: float,
    ) -> dict[str, float | list[str]]:
        """Compute all numerical features for a single candidate."""
        matched, missing, skill_pct = JobDescriptionParser.compute_skill_matches(
            features.technical_skills, job.required_skills
        )

        exp_score = self._experience_match_score(
            features.estimated_years_experience, job.min_years_experience
        )
        edu_score = self._education_match_score(
            features.education_level, job.required_education_level
        )
        keyword_score = self._keyword_overlap_score(features.keywords, job.keywords)
        cert_score = self._certification_relevance(features, job)
        project_score = self._project_relevance(features, job)

        return {
            "tfidf_similarity": round(tfidf_score, 4),
            "semantic_similarity": round(semantic_score, 4),
            "skill_match_percentage": skill_pct,
            "matched_skills_count": len(matched),
            "missing_skills_count": len(missing),
            "experience_match_score": round(exp_score, 4),
            "education_match_score": round(edu_score, 4),
            "keyword_overlap_score": round(keyword_score, 4),
            "certification_relevance_score": round(cert_score, 4),
            "project_relevance_score": round(project_score, 4),
            "matched_skills": matched,
            "missing_skills": missing,
            "estimated_experience_years": features.estimated_years_experience,
            "education_level": features.education_level,
        }

    @staticmethod
    def _experience_match_score(candidate_years: float, required_years: float) -> float:
        """
        Score experience fit on [0, 1].

        Full score when candidate meets or exceeds requirement; proportional below.
        """
        if required_years <= 0:
            return 1.0 if candidate_years > 0 else 0.5
        if candidate_years >= required_years:
            return 1.0
        return max(0.0, candidate_years / required_years)

    @staticmethod
    def _education_match_score(
        candidate_level: str, required_level: str
    ) -> float:
        """Score education fit on [0, 1] using ordinal education hierarchy."""
        cand_rank = EDUCATION_LEVELS.get(candidate_level, 0)
        req_rank = EDUCATION_LEVELS.get(required_level, 2)
        if cand_rank >= req_rank:
            return 1.0
        if req_rank == 0:
            return 0.5
        return max(0.0, cand_rank / req_rank)

    @staticmethod
    def _keyword_overlap_score(
        candidate_keywords: list[str], job_keywords: list[str]
    ) -> float:
        """Jaccard-like overlap between candidate and job keywords."""
        cand_set = set(candidate_keywords)
        job_set = set(job_keywords)
        if not job_set:
            return 0.0
        overlap = len(cand_set & job_set)
        return overlap / len(job_set)

    @staticmethod
    def _certification_relevance(features: ResumeFeatures, job: JobRequirements) -> float:
        """Fraction of job-required skills mentioned in certification text."""
        if not features.certifications:
            return 0.0
        cert_text = " ".join(features.certifications).lower()
        if not job.required_skills:
            return 0.5
        matches = sum(1 for skill in job.required_skills if skill.lower() in cert_text)
        return matches / len(job.required_skills)

    @staticmethod
    def _project_relevance(features: ResumeFeatures, job: JobRequirements) -> float:
        """Fraction of job-required skills mentioned in project descriptions."""
        if not features.projects:
            return 0.0
        project_text = " ".join(features.projects).lower()
        if not job.required_skills:
            return 0.5
        matches = sum(1 for skill in job.required_skills if skill.lower() in project_text)
        return matches / len(job.required_skills)

    @staticmethod
    def get_ml_features(df: pd.DataFrame) -> np.ndarray:
        """Extract numeric feature matrix for ML models."""
        return df[FEATURE_COLUMNS].values.astype(float)

    @staticmethod
    def normalize_feature_matrix(X: np.ndarray) -> np.ndarray:
        """Column-wise min-max normalization for ML input."""
        normalized = np.zeros_like(X, dtype=float)
        for col in range(X.shape[1]):
            normalized[:, col] = normalize_to_unit_range(X[:, col])
        return normalized
