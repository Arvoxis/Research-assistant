"""Tests for evidence_scorer module."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.evidence_scorer import score_claim


class TestScoreClaim:
    def test_no_sources(self):
        result = score_claim([])
        assert result["final"] == 0.0
        assert result["source_count"] == 0

    def test_single_web_source(self):
        result = score_claim(["Some Web Article"],
                              source_types={"Some Web Article": "web"})
        assert 0.0 < result["final"] < 1.0
        assert result["source_count"] == 1
        assert result["consistency"] == 1.0

    def test_contradicted_penalty(self):
        normal       = score_claim(["ArXiv Paper"],
                                    source_types={"ArXiv Paper": "arxiv"})
        contradicted = score_claim(["ArXiv Paper"], contradicted=True,
                                    source_types={"ArXiv Paper": "arxiv"})
        assert contradicted["final"] < normal["final"]
        assert contradicted["consistency"] == 0.5

    def test_multi_source_higher(self):
        single = score_claim(["Paper A"],
                              source_types={"Paper A": "arxiv"})
        multi  = score_claim(["Paper A", "Paper B", "Paper C"],
                              source_types={"Paper A": "arxiv",
                                            "Paper B": "arxiv",
                                            "Paper C": "web"})
        assert multi["final"] > single["final"]
        assert multi["support"] > single["support"]

    def test_diverse_sources_higher(self):
        same_type = score_claim(["Article 1", "Article 2"],
                                 source_types={"Article 1": "web",
                                               "Article 2": "web"})
        diverse   = score_claim(["ArXiv Paper", "Wikipedia Article"],
                                 source_types={"ArXiv Paper": "arxiv",
                                               "Wikipedia Article": "wikipedia"})
        assert diverse["diversity"] >= same_type["diversity"]

    def test_academic_credibility_higher(self):
        academic = score_claim(["ArXiv Paper"],
                                source_types={"ArXiv Paper": "arxiv"})
        web      = score_claim(["Web Article"],
                                source_types={"Web Article": "web"})
        assert academic["credibility"] > web["credibility"]


if __name__ == "__main__":
    passed = failed = 0
    for cls_name, cls in [
        ("TestScoreClaim", TestScoreClaim),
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
