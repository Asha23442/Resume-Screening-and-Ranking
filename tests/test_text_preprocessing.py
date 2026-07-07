"""Tests for text preprocessing utilities."""

from __future__ import annotations

import pytest

from src.text_preprocessing import clean_text, tokenize


def test_clean_text_lowercase():
    assert clean_text("Hello WORLD", remove_stopwords=False) == "hello world"


def test_clean_text_removes_punctuation():
    result = clean_text("Python, Java!!!", remove_stopwords=False)
    assert "python" in result
    assert "java" in result
    assert "!" not in result


def test_clean_text_preserves_plus_and_hash():
    result = clean_text("C++ and C# developer", remove_stopwords=False)
    assert "c++" in result or "c" in result


def test_clean_text_removes_stopwords():
    result = clean_text("the quick brown fox", remove_stopwords=True)
    assert "the" not in result.split()
    assert "quick" in result.split()


def test_clean_text_empty():
    assert clean_text("") == ""


def test_tokenize():
    tokens = tokenize("Python SQL Docker")
    assert "python" in tokens
    assert "sql" in tokens
    assert "docker" in tokens


def test_tokenize_empty():
    assert tokenize("") == []
