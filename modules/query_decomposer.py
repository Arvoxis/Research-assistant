"""
query_decomposer.py
Decomposes a user query into multiple sub-queries for broader retrieval.

Strategy:
  1. Extract primary entity via named entities → noun chunks → tokens
  2. Expand with domain-specific hints
  3. Generate aspect-based sub-queries
"""

import logging

from modules.config     import CFG
from modules.shared_nlp import get_nlp

logger = logging.getLogger(__name__)

ASPECT_TEMPLATES = [
    "{entity} causes reasons why",
    "{entity} mechanism process explained",
    "{entity} effects consequences impact",
    "{entity} solutions prevention mitigation",
]

DOMAIN_HINTS = {
    # Biology / medicine
    "breath":     ["respiratory system lung gas exchange", "breathing physiology oxygen"],
    "breathing":  ["respiratory system lung gas exchange", "breathing physiology oxygen"],
    "oxygen":     ["oxygen physiology cellular respiration", "oxygen toxicity hypoxia"],
    "llm":        ["large language model transformer", "neural network language"],
    "llms":       ["large language model transformer", "neural network language"],
    "hallucin":   ["LLM hallucination causes", "AI factual errors training data"],
    "drone":      ["unmanned aerial vehicle rotor lift", "drone flight mechanics"],
    "cancer":     ["tumor oncology treatment", "cancer biology cell growth"],
    "climate":    ["global warming greenhouse gas", "climate change carbon"],
    "vaccine":    ["immunization antibody immune response", "vaccine clinical trial"],
    "quantum":    ["quantum computing qubit", "quantum mechanics superposition"],
    "neural":     ["neural network deep learning", "backpropagation training"],
    "memory":     ["memory formation brain", "hippocampus long term memory"],
    "protein":    ["protein folding structure", "amino acid sequence function"],
    "antibiotic": ["antibiotic resistance bacteria", "antibiotic mechanism action"],
}

# Words too generic to be the primary entity
SKIP_AS_PRIMARY = {
    "how", "why", "what", "when", "where", "who", "which",
    "do", "does", "is", "are", "can", "only", "just", "very",
    "human", "humans", "people", "person", "thing", "things",
    "way", "ways", "reason", "reasons", "process", "processes",
}


class QueryDecomposer:
    """Break a research query into multiple search sub-queries."""

    def __init__(self) -> None:
        self.nlp = get_nlp()

    def decompose(self, query: str, max_subqueries: int | None = None) -> list[str]:
        """Return up to *max_subqueries* sub-queries derived from *query*."""
        if max_subqueries is None:
            max_subqueries = CFG.MAX_SUBQUERIES

        subqueries: list[str] = [query]
        doc = self.nlp(query)

        # ── Find primary entity ───────────────────────────────
        primary = self._find_primary(doc)
        if not primary:
            primary = query  # absolute fallback

        # ── Domain hint expansion ─────────────────────────────
        query_lower = query.lower()
        domain_expansions: list[str] = []
        for keyword, expansions in DOMAIN_HINTS.items():
            if keyword in query_lower:
                domain_expansions.extend(expansions)

        for exp in domain_expansions[:2]:
            if exp not in subqueries:
                subqueries.append(exp)

        # ── Aspect-based sub-queries ──────────────────────────
        for template in ASPECT_TEMPLATES:
            sq = template.format(entity=primary)
            if sq not in subqueries:
                subqueries.append(sq)

        # Deduplicate and trim
        seen: set[str] = set()
        clean: list[str] = []
        for sq in subqueries:
            k = sq.lower().strip()
            if k not in seen and len(k) > 5:
                seen.add(k)
                clean.append(sq)

        logger.debug("Decomposed '%s' → %d sub-queries", query, len(clean[:max_subqueries]))
        return clean[:max_subqueries]

    # ── Private helpers ───────────────────────────────────────

    @staticmethod
    def _find_primary(doc) -> str | None:
        """Extract the most informative noun phrase from the parsed doc."""
        # Try named entities first
        for ent in doc.ents:
            if ent.label_ not in ("DATE", "TIME", "CARDINAL", "ORDINAL"):
                if ent.text.lower() not in SKIP_AS_PRIMARY:
                    return ent.text.lower()

        # Try noun chunks — pick by most meaningful words
        chunks: list[tuple[int, str]] = []
        for chunk in doc.noun_chunks:
            text  = chunk.text.lower().strip()
            words = text.split()
            meaningful = [w for w in words if w not in SKIP_AS_PRIMARY and len(w) > 3]
            if meaningful:
                chunks.append((len(meaningful), " ".join(meaningful)))
        if chunks:
            chunks.sort(reverse=True)
            return chunks[0][1]

        # Fall back: first non-generic NOUN or PROPN token
        for token in doc:
            if (token.pos_ in ("NOUN", "PROPN")
                    and token.text.lower() not in SKIP_AS_PRIMARY
                    and len(token.text) > 3):
                return token.lemma_.lower()

        return None