# Resume Screening and Ranking System Using NLP and ML

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen.svg)](#testing-instructions)

> **GitHub Repository:** [YOUR_GITHUB_USERNAME/resume-screening-ranking-system](https://github.com/YOUR_GITHUB_USERNAME/resume-screening-ranking-system)  
> **Author:** [Your Name]  
> **Project Type:** Command-line Python application (no web/GUI interface)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Features](#features)
5. [Architecture and Workflow](#architecture-and-workflow)
6. [Project Directory Structure](#project-directory-structure)
7. [Technologies Used](#technologies-used)
8. [Dataset Explanation](#dataset-explanation)
9. [Resume Parsing Methodology](#resume-parsing-methodology)
10. [NLP Preprocessing Steps](#nlp-preprocessing-steps)
11. [TF-IDF Similarity](#tf-idf-similarity-explanation)
12. [Sentence Transformer Similarity](#sentence-transformer-similarity-explanation)
13. [Feature Engineering](#feature-engineering-explanation)
14. [Machine Learning Models](#machine-learning-models)
15. [Training Process](#training-process)
16. [Model Evaluation Metrics](#model-evaluation-metrics)
17. [Ranking Evaluation](#ranking-evaluation)
18. [Final Scoring Methodology](#final-scoring-methodology)
19. [Installation Instructions](#installation-instructions)
20. [Setup Instructions](#setup-instructions)
21. [Commands to Run the Project](#commands-to-run-the-project)
22. [CLI Reference](#cli-reference)
23. [Example Input](#example-input)
24. [Example Output](#example-output)
25. [CSV Output Explanation](#csv-output-explanation)
26. [Testing Instructions](#testing-instructions)
27. [Model Choices and Tradeoffs](#model-choices-and-tradeoffs)
28. [Limitations](#limitations)
29. [Ethical Considerations and Potential Hiring Bias](#ethical-considerations-and-potential-hiring-bias)
30. [Future Improvements](#future-improvements)
31. [Publishing to GitHub](#publishing-to-github)
32. [License](#license)
33. [Acknowledgments](#acknowledgments)

---

## Project Overview

This project implements an automated **Resume Screening and Ranking System** that:

- Parses multiple candidate resumes in **PDF** and **DOCX** formats
- Extracts structured information: skills, experience, education, certifications, and projects
- Compares each resume against a job description using **NLP techniques**
- Applies **machine learning** to predict candidate relevance
- Ranks candidates from **best fit to lowest fit** with explainable scores (0–100)
- Exports results to **CSV** and evaluation metrics to **JSON**

The entire system runs from the **command line** using Python scripts. There is **no frontend**, **no GUI**, and **no Streamlit/Flask/FastAPI** web interface.

---

## Problem Statement

Recruiters and hiring managers often receive hundreds of resumes for a single job posting. Manual review is:

- **Time-consuming** — reading each resume takes several minutes
- **Inconsistent** — different reviewers apply different standards
- **Prone to fatigue** — quality of review degrades over large volumes
- **Hard to compare** — side-by-side comparison across many candidates is difficult

This project addresses these challenges by providing an automated, reproducible, and explainable screening pipeline that supports — but does not replace — human hiring decisions.

---

## Objectives

| # | Objective | Implementation |
|---|-----------|--------------|
| 1 | Parse PDF and DOCX resumes | `src/resume_parser.py` using PyMuPDF and python-docx |
| 2 | Extract structured candidate features | `src/feature_extraction.py` with configurable `skills.json` |
| 3 | Process job descriptions | `src/job_description_parser.py` |
| 4 | Compute NLP similarity scores | `src/similarity.py` — TF-IDF and Sentence Transformers |
| 5 | Engineer ML-ready features | `src/feature_engineering.py` — 10 numerical features |
| 6 | Train and compare ML models | `src/train_model.py` — Random Forest vs Gradient Boosting |
| 7 | Evaluate model and ranking quality | `src/evaluate_model.py` — MAE, RMSE, R², Spearman, NDCG@K |
| 8 | Generate final scores and rank candidates | `src/ranking.py` — documented weighted formula |
| 9 | Export results | `outputs/candidate_rankings.csv`, `outputs/evaluation_results.json` |
| 10 | Provide synthetic demo dataset | `generate_sample_data.py` — 10 fictional resumes |

---

## Features

| Feature | Description |
|---------|-------------|
| Multi-format parsing | PDF (PyMuPDF) and DOCX (python-docx) |
| Batch processing | Process entire resume directories at once |
| Configurable skills taxonomy | External `data/skills.json` — not hardcoded |
| Dual NLP similarity | TF-IDF + Sentence Transformer (`all-MiniLM-L6-v2`) |
| Configurable similarity | Choose `tfidf`, `sentence_transformer`, or `both` |
| Feature engineering | 10 numerical ranking features per candidate |
| ML model comparison | Random Forest vs Gradient Boosting |
| Automatic model selection | Best model chosen by highest R² on test set |
| Model persistence | Saved with joblib to `models/trained_model.pkl` |
| Ranking evaluation | Spearman correlation, NDCG@3/5/10 |
| Explainable output | Matched skills, missing skills, component scores |
| CSV export | Full ranking table with all metrics |
| JSON evaluation report | Model metrics, feature importances, ranking scores |
| Synthetic demo dataset | 10 fictional resumes with ground-truth labels |
| Unit tests | 29 pytest tests covering core functionality |
| Reproducibility | Fixed random seed (42) throughout pipeline |

---

## Architecture and Workflow

```mermaid
flowchart TD
    A[Resume Files PDF/DOCX] --> B[Resume Parser]
    C[Job Description TXT] --> D[Job Description Parser]
    E[Skills Taxonomy JSON] --> F[Feature Extractor]
    B --> G[Text Preprocessing]
    D --> G
    G --> F
    F --> H[NLP Similarity Engine]
    H --> I[Feature Engineering]
    I --> J[ML Model Training]
    K[Labels CSV] --> J
    J --> L[Model Evaluation]
    L --> M[Best Model Selection]
    M --> N[Final Scoring and Ranking]
    N --> O[candidate_rankings.csv]
    L --> P[evaluation_results.json]
    M --> Q[trained_model.pkl]
```

### Pipeline Steps (executed automatically by `main.py`)

| Step | Action | Module |
|------|--------|--------|
| 1 | Parse all resumes from input directory | `resume_parser.py` |
| 2 | Read and process job description | `job_description_parser.py` |
| 3 | Extract candidate features | `feature_extraction.py` |
| 4 | Compute TF-IDF and/or Sentence Transformer similarity | `similarity.py` |
| 5 | Build numerical feature matrix | `feature_engineering.py` |
| 6 | Train Random Forest and Gradient Boosting models | `train_model.py` |
| 7 | Evaluate both models (MAE, RMSE, R²) | `evaluate_model.py` |
| 8 | Select best model and save with joblib | `train_model.py` |
| 9 | Generate final suitability scores (0–100) | `ranking.py` |
| 10 | Rank candidates and export CSV + JSON | `ranking.py`, `evaluate_model.py` |

---

## Project Directory Structure

```
resume-screening-ranking-system/
│
├── data/
│   ├── resumes/                      # 10 synthetic candidate resumes (generated)
│   │   ├── alice_smith_resume.pdf
│   │   ├── bob_jones_resume.docx
│   │   ├── charlie_brown_resume.pdf
│   │   ├── diana_prince_resume.docx
│   │   ├── evan_wright_resume.pdf
│   │   ├── fiona_gallagher_resume.docx
│   │   ├── george_green_resume.pdf
│   │   ├── hannah_abbott_resume.docx
│   │   ├── ian_malcolm_resume.pdf
│   │   └── julia_roberts_resume.docx
│   ├── job_description.txt           # Target job posting (generated)
│   ├── labels.csv                    # Synthetic relevance scores (generated)
│   └── skills.json                   # Configurable skills taxonomy
│
├── models/
│   └── trained_model.pkl             # Saved best ML model (generated)
│
├── outputs/
│   ├── candidate_rankings.csv        # Final ranked candidates (generated)
│   └── evaluation_results.json       # Model and ranking metrics (generated)
│
├── src/
│   ├── __init__.py
│   ├── resume_parser.py              # PDF/DOCX text extraction
│   ├── text_preprocessing.py         # Text cleaning and tokenization
│   ├── feature_extraction.py         # Skills, education, experience extraction
│   ├── job_description_parser.py     # Job requirement parsing
│   ├── similarity.py                 # TF-IDF and Sentence Transformer similarity
│   ├── feature_engineering.py        # Numerical feature matrix builder
│   ├── train_model.py                # ML training and model persistence
│   ├── evaluate_model.py             # Regression and ranking metrics
│   ├── ranking.py                    # Final scoring and CSV export
│   └── utils.py                      # Constants, paths, helpers
│
├── tests/
│   ├── conftest.py
│   ├── test_resume_parser.py
│   ├── test_feature_extraction.py
│   ├── test_similarity.py
│   └── test_text_preprocessing.py
│
├── main.py                           # CLI entry point — full pipeline
├── generate_sample_data.py           # Creates synthetic dataset
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Technologies Used

| Category | Library | Version | Purpose |
|----------|---------|---------|---------|
| Language | Python | 3.9+ | Core runtime |
| Data Processing | pandas | ≥1.5.0 | DataFrames, CSV I/O |
| Numerical Computing | numpy | ≥1.21.0 | Array operations |
| Machine Learning | scikit-learn | ≥1.0.0 | Models, metrics, TF-IDF |
| NLP / Embeddings | sentence-transformers | ≥2.2.0 | Semantic similarity |
| PDF Parsing | PyMuPDF (fitz) | ≥1.20.0 | PDF text extraction |
| DOCX Parsing | python-docx | ≥0.8.11 | Word document parsing |
| Model Persistence | joblib | ≥1.1.0 | Save/load trained models |
| Statistics | scipy | ≥1.7.0 | Spearman correlation |
| Testing | pytest | ≥7.0.0 | Unit tests |

---

## Dataset Explanation

The project includes a **synthetic demonstration dataset** created by `generate_sample_data.py`. All candidate names, emails, and phone numbers are **fictional** — no real personal information is used.

### Generated Files

| File | Description |
|------|-------------|
| `data/resumes/` | 10 synthetic resumes (5 PDF, 5 DOCX) |
| `data/job_description.txt` | Senior Machine Learning Engineer job posting |
| `data/labels.csv` | Synthetic relevance scores (0–5 scale) for supervised training |

### Synthetic Labels Format (`data/labels.csv`)

```csv
filename,relevance_score
alice_smith_resume.pdf,4.8
bob_jones_resume.docx,4.6
...
```

> **Important:** Synthetic labels are used **only for demonstration** because real recruiter-labeled historical hiring data is not available. In a production system, models must be trained on actual hiring outcomes with rigorous bias auditing.

### Sample Candidates (All Fictional)

| # | Filename | Background | Exp (yrs) | Synthetic Label |
|---|----------|------------|-----------|-----------------|
| 1 | fiona_gallagher_resume.docx | Senior ML Infrastructure Engineer | 8 | 4.9 |
| 2 | alice_smith_resume.pdf | Senior ML Engineer | 6 | 4.8 |
| 3 | bob_jones_resume.docx | Lead Data Scientist (PhD) | 5 | 4.6 |
| 4 | charlie_brown_resume.pdf | Data Analyst/Scientist | 4 | 3.8 |
| 5 | julia_roberts_resume.docx | ML Engineer | 3 | 3.7 |
| 6 | hannah_abbott_resume.docx | Data Science Intern | 1 | 3.0 |
| 7 | diana_prince_resume.docx | Frontend Engineer (React) | 3 | 2.2 |
| 8 | evan_wright_resume.pdf | Backend Engineer (Java) | 7 | 1.8 |
| 9 | ian_malcolm_resume.pdf | QA Automation Engineer | 5 | 1.5 |
| 10 | george_green_resume.pdf | IT Support Specialist | 2 | 0.8 |

### Target Job Description Summary

- **Role:** Senior Machine Learning Engineer
- **Required Experience:** 5+ years in production ML
- **Required Education:** Master's or PhD (Bachelor's with equivalent experience considered)
- **Required Skills:** Python, SQL, PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy, Git, Docker, Kubernetes, AWS, CI/CD, Machine Learning, Deep Learning, NLP, REST API, System Design

---

## Resume Parsing Methodology

Implemented in `src/resume_parser.py`.

### PDF Parsing (PyMuPDF)

1. Open PDF file with `fitz.open()`
2. Extract text from each page using `page.get_text("text")`
3. Concatenate pages with newline separators
4. Log warning if extraction returns empty text

### DOCX Parsing (python-docx)

1. Open document with `Document()`
2. Extract text from all non-empty paragraphs
3. Join paragraphs with newlines
4. Log warning if no text found

### Error Handling

- **File not found:** Raises `FileNotFoundError` with clear message
- **Unsupported format:** Raises `ValueError` listing supported extensions (`.pdf`, `.docx`)
- **Parse failure:** Logs error, returns empty string, continues pipeline
- **Directory scan:** Skips unsupported files with warning log

---

## NLP Preprocessing Steps

Implemented in `src/text_preprocessing.py`.

| Step | Operation | Example |
|------|-----------|---------|
| 1 | Lowercase conversion | `"Python"` → `"python"` |
| 2 | Newline/tab normalization | `"ML\nEngineer"` → `"ML Engineer"` |
| 3 | Special character removal | Preserves `+`, `#`, `-` for C++, C# |
| 4 | Whitespace collapse | `"Python   SQL"` → `"Python SQL"` |
| 5 | Stopword removal (optional) | Static English stopword list (no NLTK download) |
| 6 | Tokenization | Split into alphanumeric tokens |

---

## TF-IDF Similarity Explanation

Implemented in `src/similarity.py`.

**Term Frequency-Inverse Document Frequency (TF-IDF)** converts text into sparse numerical vectors:

- **TF (Term Frequency):** How often a term appears in a document
- **IDF (Inverse Document Frequency):** Down-weights terms common across all documents

**Process:**
1. Combine all resume texts + job description into a corpus
2. Vectorize with `TfidfVectorizer` (max 5000 features, 1–2 word n-grams, English stopwords)
3. Compute **cosine similarity** between each resume vector and the job description vector
4. Output: score in [0, 1] indicating lexical overlap

**Strengths:** Fast, interpretable, no model download required.  
**Weaknesses:** Cannot match synonyms or paraphrases (e.g., "ML engineer" vs "machine learning developer").

---

## Sentence Transformer Similarity Explanation

Implemented in `src/similarity.py` using **`all-MiniLM-L6-v2`**.

**Process:**
1. Load pretrained Sentence Transformer model (downloaded once, ~90 MB)
2. Encode each resume and the job description into 384-dimensional dense vectors
3. Compute **cosine similarity** between embeddings
4. Output: score in [0, 1] indicating semantic alignment

**Strengths:** Captures meaning beyond exact keywords; handles paraphrases and context.  
**Weaknesses:** Higher compute cost; requires internet on first run; less interpretable.

### Comparing Both Methods

Run the pipeline with different `--similarity` flags to compare ranking results:

```bash
python main.py --job data/job_description.txt --resumes data/resumes/ --similarity tfidf
python main.py --job data/job_description.txt --resumes data/resumes/ --similarity sentence_transformer
python main.py --job data/job_description.txt --resumes data/resumes/ --similarity both
```

---

## Feature Engineering Explanation

Implemented in `src/feature_engineering.py`. For each candidate, **10 numerical features** are computed:

| # | Feature | Formula / Logic | Range |
|---|---------|-----------------|-------|
| 1 | `tfidf_similarity` | TF-IDF cosine similarity vs job description | 0–1 |
| 2 | `semantic_similarity` | Sentence Transformer cosine similarity | 0–1 |
| 3 | `skill_match_percentage` | (matched required skills / total required) × 100 | 0–100 |
| 4 | `matched_skills_count` | Count of required skills found in resume | ≥ 0 |
| 5 | `missing_skills_count` | Count of required skills not found | ≥ 0 |
| 6 | `experience_match_score` | min(candidate_years / required_years, 1.0) | 0–1 |
| 7 | `education_match_score` | Ordinal comparison (PhD > Master > Bachelor > Associate) | 0–1 |
| 8 | `keyword_overlap_score` | Overlap(candidate keywords, job keywords) / job keywords | 0–1 |
| 9 | `certification_relevance_score` | Required skills mentioned in certifications / total required | 0–1 |
| 10 | `project_relevance_score` | Required skills mentioned in projects / total required | 0–1 |

Features are **column-wise min-max normalized** to [0, 1] before ML model training.

### Skills Taxonomy (`data/skills.json`)

Skills are organized into configurable categories:

```json
{
  "languages": ["python", "java", "sql", "bash", ...],
  "frameworks": ["pytorch", "tensorflow", "react", "django", ...],
  "databases": ["postgresql", "mongodb", "redis", ...],
  "tools": ["git", "docker", "kubernetes", "aws", ...],
  "methodologies": ["machine learning", "nlp", "agile", ...]
}
```

Add or remove skills in this file to customize extraction without modifying source code.

---

## Machine Learning Models

Implemented in `src/train_model.py`. Two regression models predict synthetic relevance scores:

### Random Forest Regressor

| Parameter | Value |
|-----------|-------|
| n_estimators | 100 |
| max_depth | 5 |
| random_state | 42 |

- Handles nonlinear feature interactions
- Robust to outliers
- Provides feature importances for explainability

### Gradient Boosting Regressor

| Parameter | Value |
|-----------|-------|
| n_estimators | 100 |
| max_depth | 3 |
| learning_rate | 0.1 |
| random_state | 42 |

- Sequential error correction
- Strong performance on structured tabular features
- Often outperforms Random Forest on heterogeneous features

### Model Selection

The model with the **highest R² score** on the held-out test set is automatically selected and saved to `models/trained_model.pkl` using joblib.

---

## Training Process

1. **Merge** feature matrix with synthetic labels on `filename`
2. **Split** 70% train / 30% test (random seed = 42)
3. **Normalize** features column-wise (min-max to [0, 1])
4. **Train** both Random Forest and Gradient Boosting on training set
5. **Evaluate** on held-out test set (MAE, RMSE, R²)
6. **Select** best model by highest R²
7. **Save** to `models/trained_model.pkl`
8. **Predict** relevance for all candidates using the best model

---

## Model Evaluation Metrics

### Regression Metrics (Test Set)

| Metric | Formula / Meaning | Best Direction |
|--------|-------------------|----------------|
| **MAE** | Mean Absolute Error — average prediction error | Lower is better |
| **RMSE** | Root Mean Squared Error — penalizes large errors | Lower is better |
| **R²** | Coefficient of determination — fraction of variance explained | Higher is better (max 1.0) |

### Actual Results (Verified Run)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Random Forest | 0.6367 | 0.6423 | 0.8254 |
| **Gradient Boosting** | **0.2657** | **0.3155** | **0.9579** |

**Selected model:** Gradient Boosting

### Feature Importances (Gradient Boosting)

| Feature | Importance |
|---------|------------|
| keyword_overlap_score | 0.3420 |
| tfidf_similarity | 0.2684 |
| semantic_similarity | 0.2620 |
| experience_match_score | 0.0386 |
| skill_match_percentage | 0.0314 |
| project_relevance_score | 0.0208 |
| matched_skills_count | 0.0126 |
| certification_relevance_score | 0.0142 |
| missing_skills_count | 0.0035 |
| education_match_score | 0.0064 |

---

## Ranking Evaluation

Implemented in `src/evaluate_model.py`. Predicted rankings are compared against synthetic ground-truth labels.

| Metric | Description | Interpretation |
|--------|-------------|----------------|
| **Spearman Rank Correlation** | Monotonic agreement between predicted and true order | 1.0 = perfect rank agreement |
| **NDCG@K** | Normalized Discounted Cumulative Gain at top-K | 1.0 = ideal ranking at top K positions |

### Actual Ranking Evaluation Results

| Metric | Final Score Ranking | ML Prediction Ranking |
|--------|--------------------|-----------------------|
| Spearman Correlation | 0.8303 | 0.9515 |
| NDCG@3 | 0.9974 | 0.9926 |
| NDCG@5 | 0.9332 | 0.9943 |
| NDCG@10 | 0.9866 | 0.9951 |

### Limitations of Synthetic Ranking Evaluation

- Labels are **manually assigned** for demonstration, not from real hiring outcomes
- Only **10 candidates** — too small for statistically significant ML evaluation
- Models may **overfit** to artificial label patterns
- Metrics demonstrate **methodology**, not production hiring accuracy
- A **learning-to-rank model** (LambdaMART) would be preferred with hundreds/thousands of real recruiter-labeled pairs

---

## Final Scoring Methodology

Implemented in `src/ranking.py`. The **final suitability score (0–100)** combines six components:

```
final_score = (
    0.30 × skill_match_percentage
  + 0.20 × nlp_similarity_score
  + 0.20 × experience_match_score × 100
  + 0.10 × education_match_score × 100
  + 0.10 × qualifications_score × 100
  + 0.10 × ml_prediction_normalized × 100
)
```

Where:
- `nlp_similarity_score` = average(TF-IDF, semantic) × 100
- `qualifications_score` = average(certification_relevance, project_relevance)
- `ml_prediction_normalized` = min-max normalized ML model output across all candidates

### Weight Justification

| Component | Weight | Rationale |
|-----------|--------|-----------|
| Skill Match | **30%** | Job description lists "Required Technical Skills" as primary section |
| NLP Similarity | **20%** | Captures overall textual alignment beyond explicit skill lists |
| Experience | **20%** | Role explicitly requires "5+ years" of production ML experience |
| Education | **10%** | Master's/PhD preferred but Bachelor's with experience accepted |
| Qualifications | **10%** | Certifications and projects demonstrate applied capability |
| ML Prediction | **10%** | Supervised model learns composite patterns from labeled data |

All final scores are **clamped to [0, 100]**. Weights sum to 1.0 and are defined in `src/utils.py` as `FINAL_SCORE_WEIGHTS`.

---

## Installation Instructions

### Prerequisites

- **Python 3.9** or higher
- **pip** package manager
- **Internet connection** (first run downloads Sentence Transformer model ~90 MB)
- **~500 MB disk space** for dependencies and model cache

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/YOUR_GITHUB_USERNAME/resume-screening-ranking-system.git
cd resume-screening-ranking-system

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
venv\Scripts\activate
# Windows (CMD):
venv\Scripts\activate.bat
# macOS / Linux:
source venv/bin/activate

# Install all required packages
pip install -r requirements.txt
```

### Required Packages

```
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
sentence-transformers>=2.2.0
pymupdf>=1.20.0
python-docx>=0.8.11
joblib>=1.1.0
scipy>=1.7.0
pytest>=7.0.0
```

---

## Setup Instructions

After installing dependencies, generate the synthetic dataset before running the pipeline:

```bash
# Generate 10 sample resumes, job description, and labels
python generate_sample_data.py
```

This creates:
- `data/resumes/` — 10 PDF/DOCX files
- `data/job_description.txt`
- `data/labels.csv`

Then run the full pipeline:

```bash
python main.py --job data/job_description.txt --resumes data/resumes/
```

Output files are written to:
- `outputs/candidate_rankings.csv`
- `outputs/evaluation_results.json`
- `models/trained_model.pkl`

---

## Commands to Run the Project

```bash
# ── Step 1: Install dependencies ──
pip install -r requirements.txt

# ── Step 2: Generate synthetic sample data ──
python generate_sample_data.py

# ── Step 3: Run the complete screening and ranking pipeline ──
python main.py --job data/job_description.txt --resumes data/resumes/

# ── Step 4: Run unit tests ──
pytest

# ── Optional: Compare similarity methods ──
python main.py --job data/job_description.txt --resumes data/resumes/ --similarity tfidf
python main.py --job data/job_description.txt --resumes data/resumes/ --similarity sentence_transformer
python main.py --job data/job_description.txt --resumes data/resumes/ --similarity both

# ── Optional: Verbose logging ──
python main.py --job data/job_description.txt --resumes data/resumes/ --verbose
```

---

## CLI Reference

```
usage: main.py [-h] [--job JOB] [--resumes RESUMES] [--labels LABELS]
               [--similarity {tfidf,sentence_transformer,both}] [--output OUTPUT]
               [--verbose]

Resume Screening and Ranking System Using NLP and ML

optional arguments:
  -h, --help            Show help message and exit
  --job JOB             Path to job description text file
                        (default: data/job_description.txt)
  --resumes RESUMES     Path to directory containing resume files
                        (default: data/resumes)
  --labels LABELS       Path to synthetic relevance labels CSV
                        (default: data/labels.csv)
  --similarity {tfidf,sentence_transformer,both}
                        NLP similarity method (default: both)
  --output OUTPUT       Path for ranking CSV output
                        (default: outputs/candidate_rankings.csv)
  --verbose             Enable debug logging
```

---

## Example Input

### Job Description (`data/job_description.txt`)

```
Job Title: Senior Machine Learning Engineer
Department: Artificial Intelligence & Data Science
Location: Remote / Hybrid

Role Summary:
We are looking for an experienced Senior Machine Learning Engineer to design,
build, deploy, and scale ML and deep learning models in production.

Required Experience & Education:
- Master's or Ph.D. in Computer Science, Data Science, or related field
- 5+ years of hands-on experience in training and deploying ML models

Required Technical Skills:
- Programming Languages: Python, SQL, Bash
- Frameworks: PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy
- Databases: PostgreSQL, MongoDB, Redis
- Tools: Git, Docker, Kubernetes, AWS, CI/CD
- Methodologies: Machine Learning, Deep Learning, NLP, REST API
```

### Resume Directory (`data/resumes/`)

```
alice_smith_resume.pdf        ← Senior ML Engineer (6 yrs)
bob_jones_resume.docx         ← Lead Data Scientist (5 yrs, PhD)
charlie_brown_resume.pdf      ← Data Analyst (4 yrs)
diana_prince_resume.docx      ← Frontend Engineer (3 yrs)
evan_wright_resume.pdf        ← Backend Engineer / Java (7 yrs)
fiona_gallagher_resume.docx   ← Senior ML Infrastructure (8 yrs)
george_green_resume.pdf       ← IT Support (2 yrs)
hannah_abbott_resume.docx     ← Data Science Intern (1 yr)
ian_malcolm_resume.pdf        ← QA Automation (5 yrs)
julia_roberts_resume.docx     ← ML Engineer (3 yrs)
```

---

## Example Output

### Console Output (Verified Run)

```
================================================================================
CANDIDATE RANKING RESULTS
================================================================================

Rank #1: fiona_gallagher_resume.docx
  Final Score:           68.13/100
  TF-IDF Similarity:     0.2013
  Semantic Similarity:   0.672
  Skill Match:           70.83%
  Matched Skills:        aws, bash, deep learning, docker, git, kubernetes,
                         machine learning, nlp, pandas, python, pytorch, ...
  Missing Skills:        mongodb, numpy, postgresql, redis, sql
  Est. Experience:       8.0 years
  Education Match:       0.75
  ML Predicted Score:    4.6407

Rank #2: bob_jones_resume.docx
  Final Score:           65.98/100
  TF-IDF Similarity:     0.1191
  Semantic Similarity:   0.576
  Skill Match:           62.5%
  Est. Experience:       5.0 years
  ML Predicted Score:    4.6605

Rank #3: alice_smith_resume.pdf
  Final Score:           65.96/100
  ...

Rank #10: george_green_resume.pdf
  Final Score:           24.25/100
  Skill Match:           12.5%
  Est. Experience:       2.0 years
  ML Predicted Score:    0.8001

================================================================================

Rankings exported to: outputs/candidate_rankings.csv
Evaluation results saved to: outputs/evaluation_results.json

Model Comparison:
  RandomForest: MAE=0.6367, RMSE=0.6423, R²=0.8254
  GradientBoosting: MAE=0.2657, RMSE=0.3155, R²=0.9579

Best Model: GradientBoosting
Spearman Correlation (final scores): 0.8303
```

### Full Ranking Table (Verified)

| Rank | Candidate | Final Score | Skill Match | TF-IDF | Semantic | Exp (yrs) | ML Score |
|------|-----------|-------------|-------------|--------|----------|-----------|----------|
| 1 | fiona_gallagher_resume.docx | **68.13** | 70.83% | 0.2013 | 0.6720 | 8.0 | 4.64 |
| 2 | bob_jones_resume.docx | **65.98** | 62.50% | 0.1191 | 0.5760 | 5.0 | 4.66 |
| 3 | alice_smith_resume.pdf | **65.96** | 62.50% | 0.1458 | 0.7006 | 6.0 | 4.80 |
| 4 | evan_wright_resume.pdf | 48.48 | 41.67% | 0.0500 | 0.5274 | 7.0 | 1.80 |
| 5 | julia_roberts_resume.docx | 47.27 | 50.00% | 0.1251 | 0.6141 | 3.0 | 3.70 |
| 6 | charlie_brown_resume.pdf | 44.95 | 33.33% | 0.0702 | 0.5328 | 4.0 | 3.80 |
| 7 | hannah_abbott_resume.docx | 42.34 | 58.33% | 0.1437 | 0.5984 | 1.0 | 3.00 |
| 8 | ian_malcolm_resume.pdf | 38.71 | 16.67% | 0.0523 | 0.5036 | 5.0 | 1.98 |
| 9 | diana_prince_resume.docx | 31.72 | 12.50% | 0.0344 | 0.4622 | 3.0 | 2.20 |
| 10 | george_green_resume.pdf | 24.25 | 12.50% | 0.0155 | 0.4634 | 2.0 | 0.80 |

Top ML candidates (Fiona, Bob, Alice) rank highest. Non-ML candidates (George, Diana) rank lowest — consistent with synthetic ground-truth labels.

---

## CSV Output Explanation

File: `outputs/candidate_rankings.csv`

| Column | Type | Description |
|--------|------|-------------|
| `rank` | int | Candidate rank (1 = best fit) |
| `filename` | string | Resume filename |
| `final_score` | float | Suitability score out of 100 |
| `tfidf_similarity` | float | TF-IDF cosine similarity (0–1) |
| `semantic_similarity` | float | Sentence Transformer similarity (0–1) |
| `nlp_similarity_score` | float | Average NLP similarity × 100 |
| `skill_match_percentage` | float | Percentage of required skills matched |
| `matched_skills` | string | Semicolon-separated list of matched skills |
| `missing_skills` | string | Semicolon-separated list of missing required skills |
| `estimated_experience_years` | float | Estimated years of experience |
| `education_level` | string | Detected education level (phd/master/bachelor/associate) |
| `education_match_score` | float | Education fit score (0–1) |
| `ml_predicted_relevance` | float | ML model predicted relevance (0–5 scale) |

### Evaluation JSON (`outputs/evaluation_results.json`)

Contains:
- Best model name and comparison metrics
- Feature importances from the selected model
- Test set regression metrics (MAE, RMSE, R²)
- Ranking evaluation (Spearman, NDCG@K)
- Scoring weights used
- Limitations note about synthetic data

---

## Testing Instructions

```bash
# Run all 29 tests
pytest

# Verbose output
pytest -v

# Run a specific test module
pytest tests/test_resume_parser.py
pytest tests/test_feature_extraction.py
pytest tests/test_similarity.py
pytest tests/test_text_preprocessing.py

# Run with coverage (optional, requires pytest-cov)
pytest --cov=src
```

### Test Coverage

| Test File | Tests | Covers |
|-----------|-------|--------|
| `test_resume_parser.py` | 6 | PDF/DOCX parsing, error handling, directory scan |
| `test_feature_extraction.py` | 10 | Skills, education, experience, certifications, projects |
| `test_similarity.py` | 6 | TF-IDF, Sentence Transformer, normalization |
| `test_text_preprocessing.py` | 7 | Text cleaning, stopwords, tokenization |
| **Total** | **29** | All passed |

---

## Model Choices and Tradeoffs

### TF-IDF

**Advantages:**
- Fast computation, even on large resume batches
- Interpretable — you can inspect which terms contribute to the score
- Low computational requirements, no model download needed
- Works well when job descriptions and resumes share exact terminology

**Limitations:**
- Poor semantic understanding — synonyms and paraphrases are missed
- Vocabulary dependent — terms not in training corpus score zero
- Sensitive to document length differences
- Cannot capture contextual meaning (e.g., "bank" as river vs financial institution)

### Sentence Transformers

**Advantages:**
- Better semantic matching across paraphrases and synonyms
- Understands contextual similarity between related phrases
- Pretrained on large corpora with broad domain coverage
- More robust to varied resume writing styles

**Limitations:**
- Higher computational cost per resume (embedding generation)
- Requires model download (~90 MB) on first run
- Less interpretable than TF-IDF term weights
- May reflect biases present in pretraining data

### Random Forest

**Advantages:**
- Handles nonlinear relationships between features naturally
- Robust to outliers and insensitive to feature scaling
- Provides feature importances for explainability
- Less prone to overfitting than single decision trees

**Limitations:**
- Larger model size compared to linear models
- Optimizes regression objective, not ranking directly
- May underperform on very small datasets (like our 10-sample demo)
- Less effective when features are highly correlated

### Gradient Boosting

**Advantages:**
- Strong predictive performance on structured tabular features
- Captures complex feature interactions through sequential boosting
- Often outperforms Random Forest on heterogeneous feature sets
- Selected as best model in this project (R² = 0.9579)

**Limitations:**
- Sensitive to hyperparameters (learning rate, tree depth, n_estimators)
- Can overfit small datasets without careful tuning
- Slower training than Random Forest
- Less parallelizable during training

### Why Not LambdaMART?

**LambdaMART** and other learning-to-rank algorithms (RankNet, ListNet, XGBoost Ranker) directly optimize ranking metrics like NDCG and MAP. They would be the **preferred approach** with a sufficiently large real-world recruiter-labeled dataset (hundreds to thousands of candidate-job pairs with hire/reject/interview labels).

This project uses regression models instead because:

1. The demonstration dataset has only **10 synthetic samples**
2. Real recruiter labels are **unavailable**
3. Regression on engineered features demonstrates the **full ML pipeline architecture**
4. Ranking metrics (Spearman, NDCG) still evaluate the **quality of the output order**
5. The approach is easier to explain and debug for educational purposes

With real data, the recommended upgrade path is: **LambdaMART or LightGBM Ranker** trained on pairwise or listwise ranking labels.

---

## Limitations

| Limitation | Impact |
|------------|--------|
| Synthetic labels | Do not reflect real hiring decisions or outcomes |
| Small dataset (10 samples) | ML models cannot generalize; metrics are illustrative only |
| Resume parsing quality | Depends on document formatting; complex layouts may fail |
| Skills taxonomy coverage | Only skills in `skills.json` are detected |
| Experience estimation | Heuristic-based (regex + date ranges), not structured parsing |
| No OCR support | Scanned/image-based PDFs will return empty text |
| English only | Non-English resumes are not supported |
| No ATS integration | Standalone CLI tool, not connected to HR systems |
| Single job at a time | Cannot batch-compare candidates across multiple job postings |
| No online learning | Model does not update from recruiter feedback automatically |

---

## Ethical Considerations and Potential Hiring Bias

> **This system is a decision-support tool, NOT an automatic hiring decision maker.**

Automated resume screening raises significant ethical concerns that must be addressed in any deployment:

### Decision Support, Not Decision Making

- The system **ranks and scores** candidates to assist recruiters
- It must **never** be the sole basis for hiring, rejection, or interview decisions
- All scores require **human review** by qualified hiring professionals

### Historical and Algorithmic Bias

- Training on historical hiring data can **perpetuate existing biases** related to gender, ethnicity, age, educational background, or socioeconomic status
- NLP models pretrained on internet text may encode **societal stereotypes**
- Candidates from non-traditional backgrounds or non-standard resume formats may be **unfairly penalized**

### Protected Attributes

- Protected personal attributes — including **race, gender, age, religion, disability, national origin** — must **never** be extracted or used as ranking features
- The system intentionally extracts only **professional qualifications**

### Transparency and Fairness

- Candidates should be **informed** if automated screening tools are used
- Regular **bias audits** across demographic groups are required in production
- **Formatting bias** — candidates using creative resume designs may receive lower parsing scores unrelated to their qualifications
- Recruiters should understand **how scores are computed** before relying on them

### Recommendations for Responsible Use

1. Use scores as **one input** among many in the hiring process
2. Conduct **regular fairness audits** if deployed in production
3. Allow candidates to **appeal or request human review**
4. Retrain models on **diverse, representative** labeled data
5. Monitor for **disparate impact** across protected groups
6. Document and disclose the use of AI in hiring per local regulations

---

## Future Improvements

- [ ] **Learning-to-rank models** (LambdaMART, LightGBM Ranker) with real labeled data
- [ ] **OCR support** for scanned/image-based PDF resumes (Tesseract, EasyOCR)
- [ ] **Multi-language** resume support with multilingual embeddings
- [ ] **Named Entity Recognition** (spaCy) for structured field extraction
- [ ] **SHAP values** for individual prediction explainability
- [ ] **Active learning loop** for recruiter feedback integration
- [ ] **Batch processing** across multiple job descriptions
- [ ] **Fairness metrics** (demographic parity, equalized odds, calibration)
- [ ] **Custom skills taxonomy editor** CLI tool
- [ ] **Docker containerization** for reproducible deployment
- [ ] **Config file** (YAML) for weights, model parameters, and paths
- [ ] **Resume deduplication** for duplicate submissions
- [ ] **Cover letter parsing** as additional input signal

---

## Publishing to GitHub

### Step 1: Initialize Git Repository

```bash
cd "Resume Screening and Ranking System"
git init
git add .
git commit -m "Initial commit: Resume Screening and Ranking System using NLP and ML"
```

### Step 2: Create GitHub Repository

1. Go to [https://github.com/new](https://github.com/new)
2. Repository name: `resume-screening-ranking-system`
3. Description: `Automated resume screening and candidate ranking using NLP and Machine Learning`
4. Set to **Public**
5. Do **not** initialize with README (already included)
6. Click **Create repository**

### Step 3: Push to GitHub

```bash
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/resume-screening-ranking-system.git
git push -u origin main
```

### Step 4: Update README Placeholders

Replace the following in this README:
- `YOUR_GITHUB_USERNAME` → your GitHub username
- `[Your Name]` → your full name

### What Gets Committed vs Generated

| Committed to Git | Generated at Runtime (gitignored) |
|------------------|-----------------------------------|
| Source code (`src/`, `main.py`) | `data/resumes/` |
| `data/skills.json` | `data/job_description.txt` |
| `generate_sample_data.py` | `data/labels.csv` |
| `requirements.txt`, `tests/` | `models/trained_model.pkl` |
| `README.md`, `LICENSE`, `.gitignore` | `outputs/candidate_rankings.csv` |
| | `outputs/evaluation_results.json` |

Users clone the repo, run `python generate_sample_data.py`, then `python main.py`.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for full details.

---

## Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) by UKP Lab — semantic similarity embeddings
- [scikit-learn](https://scikit-learn.org/) — machine learning models and metrics
- [PyMuPDF](https://pymupdf.readthedocs.io/) — PDF text extraction
- [python-docx](https://python-docx.readthedocs.io/) — DOCX document parsing
