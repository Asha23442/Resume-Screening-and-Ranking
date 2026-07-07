"""Tests for feature extraction functionality."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.feature_extraction import FeatureExtractor, ResumeFeatures
from src.job_description_parser import JobDescriptionParser


SAMPLE_RESUME = """
Alice Johnson
Email: alice@example.com

EDUCATION:
Master of Science in Computer Science, MIT (2019)

SKILLS:
Python, SQL, PyTorch, Scikit-Learn, Pandas, NumPy, Git, Docker, AWS,
Machine Learning, Natural Language Processing, REST API

PROFESSIONAL EXPERIENCE: (Estimated 6 years)
Senior ML Engineer at TechCorp (2022 - Present):
Built NLP models using PyTorch and deployed REST APIs on AWS with Docker.

Machine Learning Engineer at DevSystems (2019 - 2022):
Developed pipelines with Pandas and SQL. Used Random Forest models.

PROJECTS:
- NLP Semantic Search Engine using sentence transformers on AWS
- Predictive API deployed with Docker containers

CERTIFICATIONS:
AWS Certified Machine Learning - Specialty
"""


SAMPLE_JOB = """
Senior Machine Learning Engineer

Required Experience:
- 5+ years of hands-on experience in machine learning
- Master's degree in Computer Science or related field

Required Technical Skills:
- Python, SQL, PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy
- Git, Docker, Kubernetes, AWS, CI/CD
- Machine Learning, Deep Learning, Natural Language Processing, REST API
"""


@pytest.fixture
def extractor() -> FeatureExtractor:
    return FeatureExtractor()


@pytest.fixture
def job_parser() -> JobDescriptionParser:
    return JobDescriptionParser()


def test_extract_programming_languages(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert "python" in features.programming_languages
    assert "sql" in features.programming_languages


def test_extract_frameworks(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert "pytorch" in features.frameworks_tools
    assert "docker" in features.frameworks_tools


def test_extract_education_level(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert features.education_level == "master"


def test_extract_experience_years(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert features.estimated_years_experience >= 5


def test_extract_certifications(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert len(features.certifications) > 0
    assert any("aws" in c.lower() for c in features.certifications)


def test_extract_projects(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert len(features.projects) > 0


def test_extract_keywords(extractor: FeatureExtractor):
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    assert len(features.keywords) > 0


def test_resume_features_dataclass():
    features = ResumeFeatures(filename="test.pdf", raw_text="hello", cleaned_text="hello")
    assert features.filename == "test.pdf"
    assert features.technical_skills == []


def test_job_description_parsing(job_parser: JobDescriptionParser):
    job = job_parser.parse_text(SAMPLE_JOB)
    assert "python" in job.required_skills
    assert job.min_years_experience >= 5
    assert job.required_education_level in ("master", "phd", "bachelor")


def test_skill_match_computation(job_parser: JobDescriptionParser, extractor: FeatureExtractor):
    job = job_parser.parse_text(SAMPLE_JOB)
    features = extractor.extract("test.pdf", SAMPLE_RESUME)
    matched, missing, pct = JobDescriptionParser.compute_skill_matches(
        features.technical_skills, job.required_skills
    )
    assert len(matched) > 0
    assert pct > 0
    assert pct <= 100
