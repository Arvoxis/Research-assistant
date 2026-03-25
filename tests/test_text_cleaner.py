"""Tests for text_cleaner module."""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.text_cleaner import clean_document, _is_noise_line, _extract_year_from_text, clean_all


class TestIsNoiseLine:
    def test_empty_line(self):
        assert _is_noise_line("") is True

    def test_short_line(self):
        assert _is_noise_line("hello world") is True  # < MIN_LINE_WORDS

    def test_navigation_text(self):
        assert _is_noise_line("home") is True
        assert _is_noise_line("Subscribe") is True

    def test_url_line(self):
        assert _is_noise_line("https://example.com/page") is True

    def test_valid_sentence(self):
        assert _is_noise_line(
            "This is a perfectly valid sentence about research findings."
        ) is False

    def test_mostly_symbols(self):
        assert _is_noise_line("#### $$$$ %%%% @@@@ #### $$$$") is True

    def test_wiki_header(self):
        assert _is_noise_line("== Section Header ==") is True

    def test_byline(self):
        assert _is_noise_line("by John Smith") is True


class TestCleanDocument:
    def test_empty_input(self):
        assert clean_document("") == ""

    def test_removes_noise_keeps_content(self):
        text = (
            "home\n"
            "This is a valid research sentence about neural networks and deep learning.\n"
            "Subscribe to newsletter\n"
            "The model achieved significant improvements over the baseline approach."
        )
        result = clean_document(text)
        assert "neural networks" in result
        assert "Subscribe" not in result
        assert "home" not in result

    def test_fixes_wiki_links(self):
        text = "The [[protein|protein folding]] problem is important in biochemistry research today."
        result = clean_document(text)
        assert "[[" not in result
        assert "protein folding" in result

    def test_strips_reference_numbers(self):
        text = "Climate change affects biodiversity [1] and ecosystem services [2] across global regions."
        result = clean_document(text)
        assert "[1]" not in result
        assert "[2]" not in result


class TestExtractYear:
    def test_published_year(self):
        text = "This paper was published in 2023 and covers recent advances."
        year = _extract_year_from_text(text)
        assert year == 2023

    def test_copyright_year(self):
        text = "© 2021 Nature Publishing Group. All rights reserved under licence."
        year = _extract_year_from_text(text)
        assert year == 2021

    def test_no_year(self):
        text = "This text has no year information in it at all for testing."
        year = _extract_year_from_text(text)
        assert year is None

    def test_ancient_year_rejected(self):
        text = "Published in 1899 by the Royal Society of some kingdom."
        year = _extract_year_from_text(text)
        assert year is None


class TestCleanAll:
    def test_drops_short_docs(self):
        docs = [
            {"title": "Good", "content": "This is a valid research sentence about neural networks and deep learning." * 5, "source": "web"},
            {"title": "Bad",  "content": "Too short.", "source": "web"},
        ]
        result = clean_all(docs)
        assert len(result) == 1
        assert result[0]["title"] == "Good"

    def test_preserves_arxiv_year(self):
        docs = [{
            "title": "ArXiv Paper",
            "content": "The transformer architecture revolutionised natural language processing across many domains." * 3,
            "source": "arxiv",
            "year": 2020,
        }]
        result = clean_all(docs)
        assert result[0]["year"] == 2020


if __name__ == "__main__":
    # Simple test runner without pytest dependency
    passed = failed = 0
    for cls_name, cls in [
        ("TestIsNoiseLine", TestIsNoiseLine),
        ("TestCleanDocument", TestCleanDocument),
        ("TestExtractYear", TestExtractYear),
        ("TestCleanAll", TestCleanAll),
    ]:
        for method in dir(cls):
            if method.startswith("test_"):
                try:
                    getattr(cls(), method)()
                    passed += 1
                    print(f"  ✓ {cls_name}.{method}")
                except Exception as e:
                    failed += 1
                    print(f"  ✗ {cls_name}.{method}: {e}")
    print(f"\n  {passed} passed, {failed} failed")
