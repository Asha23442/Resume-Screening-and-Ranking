"""Machine learning model training for candidate relevance prediction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.feature_engineering import FEATURE_COLUMNS, FeatureEngineer
from src.utils import RANDOM_SEED, TRAINED_MODEL_PATH

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    """Container for a trained model and its evaluation metrics."""

    name: str
    model: Any
    mae: float
    rmse: float
    r2: float
    feature_importances: dict[str, float]


@dataclass
class TrainingOutput:
    """Output of the full training pipeline."""

    best_model_name: str
    best_model: Any
    results: list[ModelResult]
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    test_predictions: np.ndarray
    test_filenames: list[str]


class ModelTrainer:
    """Train and compare Random Forest and Gradient Boosting regressors."""

    def __init__(self, random_seed: int = RANDOM_SEED) -> None:
        self.random_seed = random_seed
        self._engineer = FeatureEngineer()

    def train(
        self,
        feature_df: pd.DataFrame,
        labels_df: pd.DataFrame,
        test_size: float = 0.3,
    ) -> TrainingOutput:
        """
        Train both models, evaluate on hold-out set, and select the best performer.

        Uses R² as primary selection criterion (higher is better).
        """
        merged = feature_df.merge(labels_df, on="filename", how="inner")
        if merged.empty:
            raise ValueError("No matching filenames between features and labels.")

        X = self._engineer.get_ml_features(merged)
        y = merged["relevance_score"].values.astype(float)
        filenames = merged["filename"].tolist()

        X_normalized = self._engineer.normalize_feature_matrix(X)

        X_train, X_test, y_train, y_test, fn_train, fn_test = train_test_split(
            X_normalized,
            y,
            filenames,
            test_size=test_size,
            random_state=self.random_seed,
        )

        models = {
            "RandomForest": RandomForestRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=self.random_seed,
            ),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=self.random_seed,
            ),
        }

        results: list[ModelResult] = []
        best_result: Optional[ModelResult] = None
        best_predictions: Optional[np.ndarray] = None

        for name, model in models.items():
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mae = float(mean_absolute_error(y_test, predictions))
            rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
            r2 = float(r2_score(y_test, predictions))

            importances = self._extract_feature_importances(model, name)

            result = ModelResult(
                name=name,
                model=model,
                mae=mae,
                rmse=rmse,
                r2=r2,
                feature_importances=importances,
            )
            results.append(result)
            logger.info(
                "%s — MAE: %.4f, RMSE: %.4f, R²: %.4f",
                name, mae, rmse, r2,
            )

            if best_result is None or r2 > best_result.r2:
                best_result = result
                best_predictions = predictions

        assert best_result is not None
        assert best_predictions is not None

        return TrainingOutput(
            best_model_name=best_result.name,
            best_model=best_result.model,
            results=results,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            test_predictions=best_predictions,
            test_filenames=fn_test,
        )

    def predict_all(
        self, model: Any, feature_df: pd.DataFrame
    ) -> np.ndarray:
        """Generate relevance predictions for all candidates."""
        X = self._engineer.get_ml_features(feature_df)
        X_normalized = self._engineer.normalize_feature_matrix(X)
        return model.predict(X_normalized)

    @staticmethod
    def save_model(model: Any, model_name: str, path: Path | None = None) -> Path:
        """Persist trained model using joblib."""
        save_path = path or TRAINED_MODEL_PATH
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_name": model_name, "model": model}
        joblib.dump(payload, save_path)
        logger.info("Saved trained model (%s) to %s", model_name, save_path)
        return save_path

    @staticmethod
    def load_model(path: Path | None = None) -> tuple[str, Any]:
        """Load a previously saved model."""
        load_path = path or TRAINED_MODEL_PATH
        if not load_path.exists():
            raise FileNotFoundError(f"Trained model not found at {load_path}")
        payload = joblib.load(load_path)
        return payload["model_name"], payload["model"]

    @staticmethod
    def _extract_feature_importances(model: Any, model_name: str) -> dict[str, float]:
        """Extract normalized feature importances from the trained model."""
        if hasattr(model, "feature_importances_"):
            raw = model.feature_importances_
        else:
            raw = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)

        total = raw.sum()
        if total > 0:
            normalized = raw / total
        else:
            normalized = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)

        return {
            col: float(round(normalized[i], 4))
            for i, col in enumerate(FEATURE_COLUMNS)
        }
