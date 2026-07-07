#!/usr/bin/env python3
"""
Resume Screening and Ranking System — Main CLI Entry Point.

Orchestrates the full pipeline: parsing, feature extraction, NLP similarity,
ML training, ranking, and evaluation.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on path when run as script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_model import RankingEvaluator
from src.feature_engineering import FeatureEngineer
from src.feature_extraction import FeatureExtractor
from src.job_description_parser import JobDescriptionParser
from src.ranking import CandidateRanker, RANKING_OUTPUT_FILE
from src.resume_parser import ResumeParser
from src.similarity import SimilarityCalculator, SimilarityMethod
from src.train_model import ModelTrainer
from src.utils import (
    LABELS_FILE,
    OUTPUTS_DIR,
    ensure_directories,
    load_labels,
    save_json,
    setup_logging,
)

logger = logging.getLogger(__name__)

EVALUATION_OUTPUT_FILE = OUTPUTS_DIR / "evaluation_results.json"


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Resume Screening and Ranking System Using NLP and ML",
    )
    parser.add_argument(
        "--job",
        type=Path,
        default=Path("data/job_description.txt"),
        help="Path to job description text file",
    )
    parser.add_argument(
        "--resumes",
        type=Path,
        default=Path("data/resumes"),
        help="Path to directory containing resume files (PDF/DOCX)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=LABELS_FILE,
        help="Path to synthetic relevance labels CSV",
    )
    parser.add_argument(
        "--similarity",
        choices=["tfidf", "sentence_transformer", "both"],
        default="both",
        help="NLP similarity method to use",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RANKING_OUTPUT_FILE,
        help="Path for ranking CSV output",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the complete resume screening and ranking pipeline."""
    ensure_directories()

    # --- Step 1: Parse resumes ---
    logger.info("Step 1/10: Parsing resumes from %s", args.resumes)
    resume_parser = ResumeParser()
    resume_texts = resume_parser.parse_directory(args.resumes)
    if not resume_texts:
        raise RuntimeError(f"No resumes found in {args.resumes}")

    # --- Step 2: Process job description ---
    logger.info("Step 2/10: Processing job description from %s", args.job)
    job_parser = JobDescriptionParser()
    job_requirements = job_parser.parse_file(args.job)
    logger.info(
        "Extracted %d required skills, min experience: %.1f years",
        len(job_requirements.required_skills),
        job_requirements.min_years_experience,
    )

    # --- Step 3: Extract features ---
    logger.info("Step 3/10: Extracting candidate features")
    feature_extractor = FeatureExtractor()
    resume_features = [
        feature_extractor.extract(filename, text)
        for filename, text in resume_texts.items()
    ]

    # --- Step 4: NLP similarity ---
    logger.info("Step 4/10: Computing NLP similarity scores (method=%s)", args.similarity)
    similarity_method = SimilarityMethod(args.similarity)
    similarity_calc = SimilarityCalculator(method=similarity_method)
    similarity_scores = similarity_calc.compute_similarities(
        [f.raw_text for f in resume_features],
        job_requirements.raw_text,
    )
    tfidf_scores = similarity_scores.get("tfidf", [0.0] * len(resume_features))
    semantic_scores = similarity_scores.get("semantic", [0.0] * len(resume_features))

    if args.similarity == "tfidf":
        semantic_scores = [0.0] * len(resume_features)
    elif args.similarity == "sentence_transformer":
        tfidf_scores = [0.0] * len(resume_features)

    # --- Step 5: Feature engineering ---
    logger.info("Step 5/10: Building feature matrix")
    engineer = FeatureEngineer()
    feature_df = engineer.build_feature_matrix(
        resume_features, job_requirements, tfidf_scores, semantic_scores
    )

    # --- Step 6: Load labels and train ML models ---
    logger.info("Step 6/10: Training ML models")
    labels_df = load_labels(args.labels)
    trainer = ModelTrainer()
    training_output = trainer.train(feature_df, labels_df)

    # --- Step 7: Evaluate models ---
    logger.info("Step 7/10: Evaluating models")
    evaluator = RankingEvaluator()
    model_comparison = evaluator.compare_model_results(training_output.results)

    # --- Step 8: Select best model and save ---
    logger.info(
        "Step 8/10: Best model selected: %s (R²=%.4f)",
        training_output.best_model_name,
        next(r.r2 for r in training_output.results if r.name == training_output.best_model_name),
    )
    trainer.save_model(training_output.best_model, training_output.best_model_name)

    # --- Step 9: Generate final scores and rank ---
    logger.info("Step 9/10: Generating final scores and ranking candidates")
    ml_predictions = trainer.predict_all(training_output.best_model, feature_df)
    ranker = CandidateRanker()
    scored_df = ranker.compute_final_scores(feature_df, ml_predictions)
    ranked_df = ranker.rank_candidates(scored_df)

    # --- Step 10: Export results ---
    logger.info("Step 10/10: Saving outputs")
    ranker.export_rankings(ranked_df, args.output)

    # Ranking evaluation against synthetic ground truth
    merged_eval = ranked_df.merge(labels_df, on="filename", how="inner")
    ground_truth = merged_eval["relevance_score"].values
    predicted_final = merged_eval["final_score"].values
    predicted_ml = merged_eval["ml_predicted_relevance"].values

    ranking_eval = {
        "final_score_ranking": evaluator.evaluate_ranking(predicted_final, ground_truth),
        "ml_prediction_ranking": evaluator.evaluate_ranking(predicted_ml, ground_truth),
    }

    best_result = next(
        r for r in training_output.results if r.name == training_output.best_model_name
    )

    evaluation_results = {
        "best_model": training_output.best_model_name,
        "model_comparison": model_comparison,
        "best_model_feature_importances": best_result.feature_importances,
        "test_set_regression": evaluator.regression_metrics(
            training_output.y_test, training_output.test_predictions
        ),
        "ranking_evaluation": ranking_eval,
        "similarity_method": args.similarity,
        "num_candidates": len(ranked_df),
        "scoring_weights": ranker.weights,
        "limitations_note": (
            "Ranking evaluation uses synthetic labels created for demonstration. "
            "Metrics may not reflect real-world hiring accuracy. "
            "A learning-to-rank model (e.g., LambdaMART) would be preferred with "
            "sufficient recruiter-labeled historical data."
        ),
    }

    save_json(evaluation_results, EVALUATION_OUTPUT_FILE)

    # Print summary
    print(ranker.format_ranking_summary(ranked_df))
    print(f"\nRankings exported to: {args.output}")
    print(f"Evaluation results saved to: {EVALUATION_OUTPUT_FILE}")
    print(f"\nModel Comparison:")
    for name, metrics in model_comparison.items():
        print(f"  {name}: MAE={metrics['mae']}, RMSE={metrics['rmse']}, R²={metrics['r2']}")
    print(f"\nBest Model: {training_output.best_model_name}")
    print(f"Spearman Correlation (final scores): {ranking_eval['final_score_ranking']['spearman_correlation']}")


def main() -> None:
    """Main entry point."""
    args = parse_arguments()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level)

    try:
        run_pipeline(args)
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
