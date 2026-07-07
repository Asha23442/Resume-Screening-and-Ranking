"""NLP similarity scoring using TF-IDF and Sentence Transformers."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils import SENTENCE_TRANSFORMER_MODEL

logger = logging.getLogger(__name__)


class SimilarityMethod(str, Enum):
    """Supported similarity computation methods."""

    TFIDF = "tfidf"
    SENTENCE_TRANSFORMER = "sentence_transformer"
    BOTH = "both"


class SimilarityCalculator:
    """Compute textual similarity between resumes and job descriptions."""

    def __init__(
        self,
        method: SimilarityMethod = SimilarityMethod.BOTH,
        transformer_model: str = SENTENCE_TRANSFORMER_MODEL,
    ) -> None:
        self.method = method
        self.transformer_model_name = transformer_model
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._sentence_model = None

    def compute_similarities(
        self,
        resume_texts: list[str],
        job_description: str,
    ) -> dict[str, list[float]]:
        """
        Compute similarity scores for each resume against the job description.

        Returns:
            Dictionary with keys 'tfidf' and/or 'semantic' containing score lists.
        """
        if not resume_texts:
            return {"tfidf": [], "semantic": []}

        results: dict[str, list[float]] = {}

        if self.method in (SimilarityMethod.TFIDF, SimilarityMethod.BOTH):
            results["tfidf"] = self._compute_tfidf_similarity(resume_texts, job_description)

        if self.method in (SimilarityMethod.SENTENCE_TRANSFORMER, SimilarityMethod.BOTH):
            results["semantic"] = self._compute_semantic_similarity(
                resume_texts, job_description
            )

        return results

    def _compute_tfidf_similarity(
        self, resume_texts: list[str], job_description: str
    ) -> list[float]:
        """TF-IDF vectorization followed by cosine similarity."""
        corpus = resume_texts + [job_description]
        self._vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        tfidf_matrix = self._vectorizer.fit_transform(corpus)
        job_vector = tfidf_matrix[-1]
        resume_vectors = tfidf_matrix[:-1]

        scores = cosine_similarity(resume_vectors, job_vector).flatten()
        return [float(round(s, 4)) for s in scores]

    def _compute_semantic_similarity(
        self, resume_texts: list[str], job_description: str
    ) -> list[float]:
        """Sentence Transformer embeddings followed by cosine similarity."""
        model = self._load_sentence_model()
        resume_embeddings = model.encode(resume_texts, convert_to_numpy=True, show_progress_bar=False)
        job_embedding = model.encode([job_description], convert_to_numpy=True, show_progress_bar=False)

        scores = cosine_similarity(resume_embeddings, job_embedding).flatten()
        return [float(round(s, 4)) for s in scores]

    def _load_sentence_model(self):
        """Lazy-load Sentence Transformer model."""
        if self._sentence_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading Sentence Transformer model: %s", self.transformer_model_name)
                self._sentence_model = SentenceTransformer(self.transformer_model_name)
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for semantic similarity. "
                    "Install with: pip install sentence-transformers"
                ) from exc
        return self._sentence_model

    @staticmethod
    def normalize_scores(scores: list[float]) -> np.ndarray:
        """Min-max normalize similarity scores to [0, 1]."""
        arr = np.array(scores, dtype=float)
        if len(arr) == 0:
            return arr
        min_val, max_val = arr.min(), arr.max()
        if max_val - min_val < 1e-9:
            return np.full_like(arr, 0.5)
        return (arr - min_val) / (max_val - min_val)
