"""
evidence_scorer.py
Scores each claim in the knowledge graph by evidence quality.

Score components:
  1. Source credibility  — academic papers score higher than web articles
  2. Support count       — how many distinct sources mention this claim
  3. Source diversity    — bonus if claim appears across different source types
  4. Contradiction penalty — reduce score if claim has a known contradiction

Final score is 0.0 – 1.0.  Used in report to show claim confidence.
"""

import logging
import math

from modules.config import CFG

logger = logging.getLogger(__name__)


def score_claim(sources: list[str], contradicted: bool = False,
                source_types: dict | None = None) -> dict:
    """Score a single claim given its list of supporting sources.

    Args:
        sources:       List of source titles that support this claim.
        contradicted:  Whether this claim has a known contradiction.
        source_types:  Mapping of source title → source type (arxiv/web/wikipedia).

    Returns:
        Dict with score components and final score.
    """
    if not sources:
        return {"final": 0.0, "credibility": 0.0, "support": 0.0,
                "diversity": 0.0, "consistency": 1.0, "source_count": 0}

    if source_types is None:
        source_types = {}

    # 1. Credibility — use actual source type metadata
    cred_scores = []
    for s in sources:
        stype = source_types.get(s, "web")
        cred_scores.append(CFG.SOURCE_CREDIBILITY.get(stype, 0.50))
    credibility = sum(cred_scores) / len(cred_scores)

    # 2. Support — logarithmic (1→2 matters more than 4→5)
    support_raw   = min(len(sources), CFG.MAX_SUPPORT_CAP)
    support_score = math.log1p(support_raw) / math.log1p(CFG.MAX_SUPPORT_CAP)

    # 3. Diversity — bonus for multiple source types
    actual_types = {source_types.get(s, "web") for s in sources}
    diversity    = min(len(actual_types) / 3.0, 1.0)

    # 4. Consistency — penalty if contradicted
    consistency  = 0.5 if contradicted else 1.0

    # Weighted combination
    final = (
        CFG.W_CREDIBILITY * credibility   +
        CFG.W_SUPPORT     * support_score +
        CFG.W_DIVERSITY   * diversity     +
        CFG.W_CONSISTENCY * consistency
    )

    return {
        "final":        round(final, 3),
        "credibility":  round(credibility, 3),
        "support":      round(support_score, 3),
        "diversity":    round(diversity, 3),
        "consistency":  round(consistency, 3),
        "source_count": len(sources),
    }


def score_all_claims(kg, contradictions: list[dict]) -> dict:
    """Score every edge in the knowledge graph.

    Args:
        kg:              KnowledgeGraph instance.
        contradictions:  Structured contradiction dicts from detect_contradictions().

    Returns:
        Dict mapping ``(subject, object)`` tuples to score dicts.
    """
    # Build set of contradicted subjects using structured fields
    contradicted_subjects: set[str] = set()
    for c in contradictions:
        contradicted_subjects.add(c.get("subject_a", ""))
        contradicted_subjects.add(c.get("subject_b", ""))

    scores: dict[tuple, dict] = {}
    for u, v, data in kg.graph.edges(data=True):
        is_contradicted = u in contradicted_subjects or v in contradicted_subjects
        scores[(u, v)] = score_claim(
            sources      = data.get("sources", []),
            contradicted = is_contradicted,
            source_types = data.get("source_types", {}),
        )

    logger.debug("Scored %d claims", len(scores))
    return scores