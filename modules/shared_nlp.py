"""
shared_nlp.py
Single spaCy instance shared across the entire pipeline.
Prevents loading the same model 3+ times per run (query_decomposer,
claim_extraction, graph_builder all need it).
"""

import spacy  # type: ignore

_nlp = None


def get_nlp():
    """Return the shared spaCy model, loading it only once."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp
