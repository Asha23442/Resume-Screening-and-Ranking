"""Tests for resume parsing functionality."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest
from docx import Document

from src.resume_parser import ResumeParser, SUPPORTED_EXTENSIONS


@pytest.fixture
def parser() -> ResumeParser:
    return ResumeParser()


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Create a temporary PDF resume for testing."""
    pdf_path = tmp_path / "test_resume.pdf"
    doc = fitz.open()
    page = doc.new_page()
    rect = fitz.Rect(50, 50, 550, 750)
    text = (
        "John Doe\n"
        "Email: john@example.com\n\n"
        "SKILLS: Python, SQL, PyTorch, Scikit-Learn, Docker, AWS\n\n"
        "EXPERIENCE: 5 years of machine learning experience\n"
    )
    page.insert_textbox(rect, text, fontsize=10)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_docx(tmp_path: Path) -> Path:
    """Create a temporary DOCX resume for testing."""
    docx_path = tmp_path / "test_resume.docx"
    doc = Document()
    doc.add_heading("Jane Smith", level=0)
    doc.add_paragraph("Skills: Python, TensorFlow, Pandas, Git, REST API")
    doc.add_paragraph("Experience: 3 years as Data Scientist")
    doc.save(str(docx_path))
    return docx_path


def test_supported_extensions():
    assert ".pdf" in SUPPORTED_EXTENSIONS
    assert ".docx" in SUPPORTED_EXTENSIONS


def test_parse_pdf(parser: ResumeParser, sample_pdf: Path):
    text = parser.parse_file(sample_pdf)
    assert "Python" in text
    assert "machine learning" in text.lower()
    assert len(text) > 0


def test_parse_docx(parser: ResumeParser, sample_docx: Path):
    text = parser.parse_file(sample_docx)
    assert "Python" in text
    assert "TensorFlow" in text
    assert len(text) > 0


def test_parse_nonexistent_file(parser: ResumeParser, tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        parser.parse_file(tmp_path / "missing.pdf")


def test_parse_unsupported_format(parser: ResumeParser, tmp_path: Path):
    bad_file = tmp_path / "resume.txt"
    bad_file.write_text("plain text resume")
    with pytest.raises(ValueError, match="Unsupported"):
        parser.parse_file(bad_file)


def test_parse_directory(parser: ResumeParser, sample_pdf: Path, sample_docx: Path, tmp_path: Path):
    import shutil

    resume_dir = tmp_path / "resumes"
    resume_dir.mkdir()
    shutil.copy(sample_pdf, resume_dir / "a.pdf")
    shutil.copy(sample_docx, resume_dir / "b.docx")
    (resume_dir / "ignore.txt").write_text("skip me")

    results = parser.parse_directory(resume_dir)
    assert len(results) == 2
    assert "a.pdf" in results
    assert "b.docx" in results
