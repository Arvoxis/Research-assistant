"""
evaluator.py
RAGAS-inspired evaluation of research output quality.
No ground truth needed — fully reference-free.

Metrics:
  1. Retrieval Relevance   — how well do retrieved docs match the query?
  2. Claim Groundedness    — are claims actually supported by source text?
  3. Source Coverage       — how diverse are the sources?
  4. Graph Density         — how rich is the knowledge graph?
  5. Claim Confidence      — average evidence score across claims
  6. Overall Score         — weighted combination

All scores are 0.0 – 1.0.
"""

import logging

import numpy as np

from modules.config       import CFG
from modules.shared_model import encode

logger = logging.getLogger(__name__)


def evaluate(
    query:        str,
    top_docs:     list[dict],
    kg,
    claim_scores: dict,
) -> dict:
    """Run all evaluation metrics and return a full report.

    Args:
        query:         Original research query.
        top_docs:      Documents used in analysis.
        kg:            KnowledgeGraph instance.
        claim_scores:  Output from evidence_scorer.score_all_claims().

    Returns:
        Dict with individual metric scores and overall score.
    """
    r1 = _retrieval_relevance(query, top_docs)
    r2 = _claim_groundedness(top_docs, kg)
    r3 = _source_coverage(top_docs)
    r4 = _graph_density(kg)
    r5 = _claim_confidence(claim_scores)

    overall = (
        0.30 * r1["score"] +
        0.25 * r2["score"] +
        0.20 * r3["score"] +
        0.15 * r4["score"] +
        0.10 * r5["score"]
    )

    logger.info("Evaluation: overall=%.3f", overall)

    return {
        "overall":             round(overall, 3),
        "retrieval_relevance": r1,
        "claim_groundedness":  r2,
        "source_coverage":     r3,
        "graph_density":       r4,
        "claim_confidence":    r5,
    }


# ── Metric implementations ────────────────────────────────────────

def _retrieval_relevance(query: str, docs: list[dict]) -> dict:
    """Cosine similarity between query and document embeddings."""
    if not docs:
        return {"score": 0.0, "detail": "No documents retrieved", "verdict": "Poor"}

    texts    = [d["content"][:500] for d in docs]
    doc_embs = encode(texts, normalize=True)
    q_emb    = encode([query], normalize=True)[0]
    sims     = np.dot(doc_embs, q_emb)

    avg_sim  = float(np.mean(sims))
    min_sim  = float(np.min(sims))
    max_sim  = float(np.max(sims))

    return {
        "score":   round(avg_sim, 3),
        "detail":  f"avg={avg_sim:.3f}, min={min_sim:.3f}, max={max_sim:.3f}",
        "verdict": _verdict(avg_sim, thresholds=(0.4, 0.6, 0.75)),
    }


def _claim_groundedness(docs: list[dict], kg) -> dict:
    """Check if extracted claims are grounded in source documents."""
    edges = list(kg.graph.edges(data=True))
    if not edges or not docs:
        return {"score": 0.0, "detail": "No claims or documents", "verdict": "Poor"}

    claim_texts = [f"{u} {d['relation']} {v}" for u, v, d in edges]
    doc_texts   = [doc["content"][:800] for doc in docs]

    claim_embs = encode(claim_texts, normalize=True)
    doc_embs   = encode(doc_texts,   normalize=True)

    grounded_count = 0
    for c_emb in claim_embs:
        sims = np.dot(doc_embs, c_emb)
        if float(np.max(sims)) >= CFG.GROUNDEDNESS_THRESHOLD:
            grounded_count += 1

    score = grounded_count / len(claim_texts) if claim_texts else 0.0

    return {
        "score":   round(score, 3),
        "detail":  f"{grounded_count}/{len(claim_texts)} claims grounded in sources",
        "verdict": _verdict(score, thresholds=(0.5, 0.7, 0.85)),
    }


def _source_coverage(docs: list[dict]) -> dict:
    """Evaluate diversity and distribution of source types."""
    if not docs:
        return {"score": 0.0, "detail": "No documents", "verdict": "Poor"}

    source_types   = {d["source"] for d in docs}
    n_types        = len(source_types)
    n_docs         = len(docs)

    academic       = sum(1 for d in docs if d["source"] in ("arxiv", "semantic_scholar"))
    academic_ratio = academic / n_docs

    years       = [d["year"] for d in docs if d.get("year")]
    year_spread = (max(years) - min(years)) / 10.0 if len(years) >= 2 else 0.0
    year_spread = min(year_spread, 1.0)

    score = (
        0.30 * min(n_types / 3.0, 1.0) +
        0.30 * min(n_docs  / 10.0, 1.0) +
        0.25 * academic_ratio +
        0.15 * year_spread
    )

    return {
        "score":   round(score, 3),
        "detail":  (f"{n_docs} docs, {n_types} source type(s), "
                    f"{academic} academic ({academic_ratio:.0%})"),
        "verdict": _verdict(score, thresholds=(0.3, 0.5, 0.7)),
    }


def _graph_density(kg) -> dict:
    """Evaluate how rich the knowledge graph is."""
    n_nodes = kg.graph.number_of_nodes()
    n_edges = kg.graph.number_of_edges()

    if n_edges == 0:
        return {"score": 0.0, "detail": "Empty graph", "verdict": "Poor"}

    weights      = [d["weight"] for _, _, d in kg.graph.edges(data=True)]
    max_weight   = max(weights) if weights else 1
    weight_score = min((max_weight - 1) / 4.0, 1.0)

    multi_source = sum(1 for w in weights if w > 1)
    ms_ratio     = multi_source / len(weights) if weights else 0.0

    score = (
        0.40 * min(n_edges / 15.0, 1.0) +
        0.30 * ms_ratio +
        0.30 * weight_score
    )

    return {
        "score":   round(score, 3),
        "detail":  (f"{n_nodes} nodes, {n_edges} edges, "
                    f"max support={max_weight}, "
                    f"multi-source edges={multi_source}"),
        "verdict": _verdict(score, thresholds=(0.2, 0.4, 0.6)),
    }


def _claim_confidence(claim_scores: dict) -> dict:
    """Average confidence of extracted claims."""
    if not claim_scores:
        return {"score": 0.0, "detail": "No scored claims", "verdict": "Poor"}

    finals = [v["final"] for v in claim_scores.values()]
    avg    = float(np.mean(finals))
    high   = sum(1 for f in finals if f >= 0.6)

    return {
        "score":   round(avg, 3),
        "detail":  f"{high}/{len(finals)} high-confidence claims (≥0.6)",
        "verdict": _verdict(avg, thresholds=(0.3, 0.5, 0.65)),
    }


def _verdict(score: float, thresholds: tuple) -> str:
    """Return a human label for a numeric score."""
    low, mid, high = thresholds
    if score >= high:   return "Strong"
    if score >= mid:    return "Moderate"
    if score >= low:    return "Weak"
    return "Poor"