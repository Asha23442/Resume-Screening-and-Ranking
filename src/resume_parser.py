"""Resume parsing module for PDF and DOCX formats."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from docx import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


class ResumeParser:
    """Extract and clean text from resume files in PDF or DOCX format."""

    def parse_file(self, file_path: Path) -> str:
        """
        Parse a single resume file and return extracted text.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is unsupported.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Resume file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(path)
        if suffix == ".docx":
            return self._parse_docx(path)

        raise ValueError(
            f"Unsupported resume format '{suffix}'. Supported: {SUPPORTED_EXTENSIONS}"
        )

    def parse_directory(self, directory: Path) -> dict[str, str]:
        """
        Parse all supported resume files in a directory.

        Returns:
            Mapping of filename to extracted text.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Resume directory not found: {directory}")

        resumes: dict[str, str] = {}
        for file_path in sorted(directory.iterdir()):
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                logger.warning("Skipping unsupported file: %s", file_path.name)
                continue
            try:
                resumes[file_path.name] = self.parse_file(file_path)
                logger.info("Parsed resume: %s", file_path.name)
            except Exception as exc:
                logger.error("Failed to parse %s: %s", file_path.name, exc)
        return resumes

    def _parse_pdf(self, file_path: Path) -> str:
        """Extract text from a PDF using PyMuPDF."""
        try:
            with fitz.open(str(file_path)) as doc:
                pages = [page.get_text("text") for page in doc]
            text = "\n".join(pages)
            return self._postprocess(text, file_path.name)
        except Exception as exc:
            logger.error("PDF parsing error for %s: %s", file_path.name, exc)
            return ""

    def _parse_docx(self, file_path: Path) -> str:
        """Extract text from a DOCX file using python-docx."""
        try:
            document = Document(str(file_path))
            paragraphs = [para.text for para in document.paragraphs if para.text.strip()]
            text = "\n".join(paragraphs)
            return self._postprocess(text, file_path.name)
        except Exception as exc:
            logger.error("DOCX parsing error for %s: %s", file_path.name, exc)
            return ""

    def _postprocess(self, text: str, filename: str) -> str:
        """Basic cleanup after extraction; warn on empty results."""
        cleaned = text.strip()
        if not cleaned:
            logger.warning("No text extracted from resume: %s", filename)
        return cleaned


def parse_resume(file_path: Path) -> str:
    """Convenience function to parse a single resume."""
    return ResumeParser().parse_file(file_path)
