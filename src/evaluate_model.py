"""Model and ranking evaluation metrics."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

logger = logging.getLogger(__name__)


class RankingEvaluator:
    """Evaluate regression and ranking performance."""

    @staticmethod
    def regression_metrics(
        y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        """Compute MAE, RMSE, and R² for regression predictions."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
        return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}

    @staticmethod
    def spearman_correlation(
        predicted_scores: np.ndarray, ground_truth: np.ndarray
    ) -> float:
        """
        Spearman rank correlation between predicted and true relevance scores.

        Values near 1.0 indicate strong rank agreement.
        """
        if len(predicted_scores) < 2:
            return 0.0
        correlation, _ = spearmanr(predicted_scores, ground_truth)
        if np.isnan(correlation):
            return 0.0
        return float(round(correlation, 4))

    @staticmethod
    def ndcg_at_k(
        predicted_scores: np.ndarray,
        ground_truth: np.ndarray,
        k: Optional[int] = None,
    ) -> float:
        """
        Normalized Discounted Cumulative Gain at K.

        Measures ranking quality with emphasis on top positions.
        """
        if len(predicted_scores) == 0:
            return 0.0

        k = k or len(predicted_scores)
        k = min(k, len(predicted_scores))

        # ndcg_score expects 2D arrays: (n_samples, n_labels)
        y_true = np.array([ground_truth])
        y_score = np.array([predicted_scores])

        try:
            score = float(ndcg_score(y_true, y_score, k=k))
        except ValueError:
            score = 0.0
        return round(score, 4)

    @staticmethod
    def evaluate_ranking(
        predicted_scores: np.ndarray,
        ground_truth: np.ndarray,
        k_values: Optional[list[int]] = None,
    ) -> dict[str, float]:
        """Compute all ranking evaluation metrics."""
        k_values = k_values or [3, 5, 10]
        results: dict[str, float] = {
            "spearman_correlation": RankingEvaluator.spearman_correlation(
                predicted_scores, ground_truth
            ),
        }
        for k in k_values:
            if k <= len(predicted_scores):
                results[f"ndcg@{k}"] = RankingEvaluator.ndcg_at_k(
                    predicted_scores, ground_truth, k=k
                )
        return results

    @staticmethod
    def compare_model_results(model_results: list) -> dict[str, dict[str, float]]:
        """Format model comparison metrics from training results."""
        comparison: dict[str, dict[str, float]] = {}
        for result in model_results:
            comparison[result.name] = {
                "mae": round(result.mae, 4),
                "rmse": round(result.rmse, 4),
                "r2": round(result.r2, 4),
            }
        return comparison
