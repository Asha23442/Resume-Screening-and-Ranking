"""Shared utilities, constants, and configuration for the resume screening pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Reproducibility
RANDOM_SEED: int = 42

# Default paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESUMES_DIR = DATA_DIR / "resumes"
JOB_DESCRIPTION_FILE = DATA_DIR / "job_description.txt"
LABELS_FILE = DATA_DIR / "labels.csv"
SKILLS_FILE = DATA_DIR / "skills.json"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TRAINED_MODEL_PATH = MODELS_DIR / "trained_model.pkl"

# Sentence Transformer model
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"

# Final scoring weights — justified by job-description section emphasis:
# Required Technical Skills (30%), Experience (20%), overall textual relevance (20%),
# Education requirements (10%), certifications/projects (10%), ML-learned composite (10%).
FINAL_SCORE_WEIGHTS: dict[str, float] = {
    "skill_match": 0.30,
    "nlp_similarity": 0.20,
    "experience": 0.20,
    "education": 0.10,
    "qualifications": 0.10,
    "ml_prediction": 0.10,
}

# Education level hierarchy (higher = more advanced)
EDUCATION_LEVELS: dict[str, int] = {
    "associate": 1,
    "bachelor": 2,
    "master": 3,
    "phd": 4,
    "doctorate": 4,
}


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger for CLI execution."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def ensure_directories() -> None:
    """Create output and model directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_skills_taxonomy(skills_path: Path | None = None) -> dict[str, list[str]]:
    """Load the configurable skills taxonomy from JSON."""
    path = skills_path or SKILLS_FILE
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_labels(labels_path: Path | None = None) -> pd.DataFrame:
    """Load synthetic ground-truth relevance labels."""
    path = labels_path or LABELS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Labels file not found at {path}. Run `python generate_sample_data.py` first."
        )
    return pd.read_csv(path)


def normalize_to_unit_range(values: np.ndarray) -> np.ndarray:
    """Min-max normalize array to [0, 1]; constant arrays return 0.5."""
    arr = np.asarray(values, dtype=float)
    min_val, max_val = arr.min(), arr.max()
    if max_val - min_val < 1e-9:
        return np.full_like(arr, 0.5)
    return (arr - min_val) / (max_val - min_val)


def clamp_score(score: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a numeric score to [low, high]."""
    return float(max(low, min(high, score)))


def save_json(data: dict[str, Any], path: Path) -> None:
    """Write dictionary to JSON with pretty formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
