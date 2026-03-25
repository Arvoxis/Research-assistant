"""
source_balancer.py
Ensures the final document set has a healthy mix of source types.

Without this, web articles dominate because there are more of them
and they use simpler language that scores higher in embedding similarity.

Strategy:
  - Reserve slots for academic sources (arxiv, semantic_scholar)
  - Fill remaining slots with best-scoring non-academic sources
  - Never let any single source type exceed MAX_SOURCE_RATIO
"""

import logging

import numpy as np

from modules.config       import CFG
from modules.shared_model import encode

logger = logging.getLogger(__name__)


def balance_sources(
    docs: list[dict],
    query: str,
    total_k: int | None = None,
    doc_embeddings: np.ndarray | None = None,
) -> list[dict]:
    """Select *total_k* documents with enforced source diversity.

    Args:
        docs:            All retrieved documents.
        query:           Original query string (for relevance scoring).
        total_k:         How many documents to return.
        doc_embeddings:  Pre-computed document embeddings (avoids re-encoding).

    Returns:
        Balanced list of up to *total_k* documents.
    """
    if not docs:
        return []

    if total_k is None:
        total_k = CFG.TOP_DOCS_K
    total_k = min(total_k, len(docs))

    # Score all docs by relevance — reuse pre-computed embeds if available
    if doc_embeddings is None:
        texts          = [d["content"] for d in docs]
        doc_embeddings = encode(texts, normalize=True)

    query_emb = encode([query], normalize=True)[0]
    scores    = np.dot(doc_embeddings, query_emb)

    # Sort by relevance
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)

    academic_sources = {"arxiv", "semantic_scholar"}
    min_academic     = max(1, int(total_k * CFG.MIN_ACADEMIC_RATIO))

    # Separate academic and non-academic
    academic     = [(s, d) for s, d in ranked if d["source"] in academic_sources]
    non_academic = [(s, d) for s, d in ranked if d["source"] not in academic_sources]

    selected: list[dict]      = []
    src_counts: dict[str, int] = {}

    # Hard floor: if ANY academic papers exist, guarantee at least N are selected
    hard_floor = CFG.MIN_ACADEMIC_FLOOR if academic else 0
    min_academic = max(min_academic, hard_floor)

    # Fill academic slots first
    for _score, doc in academic:
        if len([d for d in selected if d["source"] in academic_sources]) >= min_academic:
            break
        selected.append(doc)
        src_counts[doc["source"]] = src_counts.get(doc["source"], 0) + 1

    # Fill remaining slots with best non-academic (respecting max ratio)
    max_per_source = max(1, int(total_k * CFG.MAX_SOURCE_RATIO))

    for _score, doc in non_academic:
        if len(selected) >= total_k:
            break
        src = doc["source"]
        if src_counts.get(src, 0) >= max_per_source:
            continue
        selected.append(doc)
        src_counts[src] = src_counts.get(src, 0) + 1

    # If we still have slots, fill with more academic
    for _score, doc in academic:
        if len(selected) >= total_k:
            break
        if doc not in selected:
            selected.append(doc)

    logger.debug("Balanced to %d docs: %s", len(selected), dict(src_counts))
    return selected[:total_k]


def get_source_credibility(source: str) -> float:
    """Return credibility score for a source type."""
    return CFG.SOURCE_CREDIBILITY.get(source, 0.50)