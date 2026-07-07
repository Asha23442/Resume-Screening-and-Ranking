"""Tests for NLP similarity scoring."""

from __future__ import annotations

import numpy as np
import pytest

from src.similarity import SimilarityCalculator, SimilarityMethod


RESUME_ML = (
    "Senior Machine Learning Engineer with Python, PyTorch, TensorFlow, "
    "Scikit-Learn, NLP, and AWS experience. Built ML pipelines and REST APIs."
)

RESUME_FRONTEND = (
    "Frontend Developer skilled in React, JavaScript, HTML, CSS, and TypeScript. "
    "Built responsive web applications."
)

JOB_DESCRIPTION = (
    "We need a Senior Machine Learning Engineer with Python, PyTorch, "
    "TensorFlow, NLP, Docker, AWS, and 5+ years of ML experience."
)


@pytest.fixture
def tfidf_calculator() -> SimilarityCalculator:
    return SimilarityCalculator(method=SimilarityMethod.TFIDF)


def test_tfidf_similarity_scores(tfidf_calculator: SimilarityCalculator):
    scores = tfidf_calculator.compute_similarities(
        [RESUME_ML, RESUME_FRONTEND], JOB_DESCRIPTION
    )
    assert "tfidf" in scores
    assert len(scores["tfidf"]) == 2
    assert all(0.0 <= s <= 1.0 for s in scores["tfidf"])
    # ML resume should score higher than frontend resume
    assert scores["tfidf"][0] > scores["tfidf"][1]


def test_semantic_similarity_scores():
    calculator = SimilarityCalculator(method=SimilarityMethod.SENTENCE_TRANSFORMER)
    scores = calculator.compute_similarities(
        [RESUME_ML, RESUME_FRONTEND], JOB_DESCRIPTION
    )
    assert "semantic" in scores
    assert len(scores["semantic"]) == 2
    assert all(0.0 <= s <= 1.0 for s in scores["semantic"])
    assert scores["semantic"][0] > scores["semantic"][1]


def test_both_similarity_methods():
    calculator = SimilarityCalculator(method=SimilarityMethod.BOTH)
    scores = calculator.compute_similarities([RESUME_ML], JOB_DESCRIPTION)
    assert "tfidf" in scores
    assert "semantic" in scores
    assert len(scores["tfidf"]) == 1
    assert len(scores["semantic"]) == 1


def test_normalize_scores():
    scores = [0.1, 0.5, 0.9]
    normalized = SimilarityCalculator.normalize_scores(scores)
    assert np.isclose(normalized.min(), 0.0)
    assert np.isclose(normalized.max(), 1.0)


def test_normalize_constant_scores():
    scores = [0.5, 0.5, 0.5]
    normalized = SimilarityCalculator.normalize_scores(scores)
    assert all(v == 0.5 for v in normalized)


def test_empty_resume_list(tfidf_calculator: SimilarityCalculator):
    scores = tfidf_calculator.compute_similarities([], JOB_DESCRIPTION)
    assert scores["tfidf"] == []
