"""
shared_model.py
Single SentenceTransformer instance shared across the entire pipeline.
Prevents loading the same 90 MB model 3+ times per run.
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

from modules.config import CFG

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Return the shared embedding model, loading it only once."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", CFG.MODEL_NAME)
        _model = SentenceTransformer(CFG.MODEL_NAME)
    return _model


def encode(texts: list[str], normalize: bool = True) -> np.ndarray:
    """Convenience wrapper — encode a list of texts and return float32 embeddings."""
    model = get_model()
    embeddings = model.encode(
        texts, normalize_embeddings=normalize, show_progress_bar=False
    )
    return embeddings.astype("float32")