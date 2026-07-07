"""Candidate scoring, ranking, and CSV export."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.utils import (
    FINAL_SCORE_WEIGHTS,
    OUTPUTS_DIR,
    clamp_score,
    normalize_to_unit_range,
)

logger = logging.getLogger(__name__)

RANKING_OUTPUT_FILE = OUTPUTS_DIR / "candidate_rankings.csv"


class CandidateRanker:
    """
    Generate final suitability scores and rank candidates.

    Final Score Formula (documented weights in utils.FINAL_SCORE_WEIGHTS):
    -----------------------------------------------------------------------
    final_score = (
        w_skill    * skill_match_percentage           (0-100, already scaled)
      + w_nlp      * nlp_similarity_score             (0-100, avg of TF-IDF & semantic)
      + w_exp      * experience_match_score * 100     (0-100)
      + w_edu      * education_match_score * 100      (0-100)
      + w_qual     * qualifications_score * 100       (0-100, avg cert & project relevance)
      + w_ml       * ml_prediction_score * 100        (0-100, min-max normalized ML output)
    )

    Weight rationale:
    - skill_match (30%): Job description emphasizes required technical skills.
    - nlp_similarity (20%): Captures overall textual alignment beyond keyword lists.
    - experience (20%): Role requires 5+ years of production ML experience.
    - education (10%): Advanced degree preferred but not sole criterion.
    - qualifications (10%): Certifications and projects indicate applied capability.
    - ml_prediction (10%): Supervised model learns composite patterns from labels.
    """

    def __init__(self, weights: Optional[dict[str, float]] = None) -> None:
        self.weights = weights or FINAL_SCORE_WEIGHTS

    def compute_final_scores(
        self,
        feature_df: pd.DataFrame,
        ml_predictions: np.ndarray,
    ) -> pd.DataFrame:
        """Compute final suitability scores for all candidates."""
        df = feature_df.copy()
        ml_normalized = normalize_to_unit_range(ml_predictions)

        nlp_scores = (
            df["tfidf_similarity"].values + df["semantic_similarity"].values
        ) / 2.0 * 100.0

        qualifications = (
            df["certification_relevance_score"].values
            + df["project_relevance_score"].values
        ) / 2.0

        final_scores = (
            self.weights["skill_match"] * df["skill_match_percentage"].values
            + self.weights["nlp_similarity"] * nlp_scores
            + self.weights["experience"] * df["experience_match_score"].values * 100.0
            + self.weights["education"] * df["education_match_score"].values * 100.0
            + self.weights["qualifications"] * qualifications * 100.0
            + self.weights["ml_prediction"] * ml_normalized * 100.0
        )

        df["nlp_similarity_score"] = np.round(nlp_scores, 2)
        df["ml_predicted_relevance"] = np.round(ml_predictions, 4)
        df["ml_prediction_normalized"] = np.round(ml_normalized, 4)
        df["final_score"] = np.round(
            [clamp_score(s) for s in final_scores], 2
        )

        return df

    def rank_candidates(self, scored_df: pd.DataFrame) -> pd.DataFrame:
        """Sort candidates by final score descending and assign ranks."""
        ranked = scored_df.sort_values("final_score", ascending=False).reset_index(drop=True)
        ranked.insert(0, "rank", range(1, len(ranked) + 1))
        return ranked

    def export_rankings(
        self,
        ranked_df: pd.DataFrame,
        output_path: Path | None = None,
    ) -> Path:
        """Export ranking results to CSV."""
        path = output_path or RANKING_OUTPUT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)

        export_cols = [
            "rank",
            "filename",
            "final_score",
            "tfidf_similarity",
            "semantic_similarity",
            "nlp_similarity_score",
            "skill_match_percentage",
            "matched_skills",
            "missing_skills",
            "estimated_experience_years",
            "education_level",
            "education_match_score",
            "ml_predicted_relevance",
        ]

        export_df = ranked_df[export_cols].copy()
        export_df["matched_skills"] = export_df["matched_skills"].apply(
            lambda x: "; ".join(x) if isinstance(x, list) else str(x)
        )
        export_df["missing_skills"] = export_df["missing_skills"].apply(
            lambda x: "; ".join(x) if isinstance(x, list) else str(x)
        )

        export_df.to_csv(path, index=False)
        logger.info("Exported candidate rankings to %s", path)
        return path

    def format_ranking_summary(self, ranked_df: pd.DataFrame) -> str:
        """Create a human-readable ranking summary for console output."""
        lines = [
            "\n" + "=" * 80,
            "CANDIDATE RANKING RESULTS",
            "=" * 80,
        ]
        for _, row in ranked_df.iterrows():
            matched = row.get("matched_skills", [])
            missing = row.get("missing_skills", [])
            if isinstance(matched, str):
                matched_str = matched
            else:
                matched_str = ", ".join(matched) if matched else "None"
            if isinstance(missing, str):
                missing_str = missing
            else:
                missing_str = ", ".join(missing) if missing else "None"

            lines.extend([
                f"\nRank #{int(row['rank'])}: {row['filename']}",
                f"  Final Score:           {row['final_score']}/100",
                f"  TF-IDF Similarity:     {row['tfidf_similarity']}",
                f"  Semantic Similarity:   {row['semantic_similarity']}",
                f"  Skill Match:           {row['skill_match_percentage']}%",
                f"  Matched Skills:        {matched_str}",
                f"  Missing Skills:        {missing_str}",
                f"  Est. Experience:       {row['estimated_experience_years']} years",
                f"  Education Match:       {row['education_match_score']}",
                f"  ML Predicted Score:    {row['ml_predicted_relevance']}",
            ])
        lines.append("\n" + "=" * 80)
        return "\n".join(lines)

    @staticmethod
    def get_score_breakdown(row: pd.Series) -> dict[str, float]:
        """Return component contributions for a single candidate (for documentation)."""
        return {
            "skill_contribution": round(
                FINAL_SCORE_WEIGHTS["skill_match"] * row["skill_match_percentage"], 2
            ),
            "nlp_contribution": round(
                FINAL_SCORE_WEIGHTS["nlp_similarity"] * row["nlp_similarity_score"], 2
            ),
            "experience_contribution": round(
                FINAL_SCORE_WEIGHTS["experience"] * row["experience_match_score"] * 100, 2
            ),
            "education_contribution": round(
                FINAL_SCORE_WEIGHTS["education"] * row["education_match_score"] * 100, 2
            ),
        }
