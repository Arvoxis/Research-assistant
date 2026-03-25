"""
config.py
Centralised configuration for the Research Intelligence Engine.

All tunable thresholds, constants, and pipeline parameters live here.
Import from any module:  from modules.config import CFG
"""

from datetime import datetime


class _Config:
    """Immutable-ish config namespace.  Access fields as CFG.FIELD_NAME."""

    # ── Pipeline ─────────────────────────────────────────────────
    TOP_DOCS_K: int            = 20
    TOP_TRIPLES_K: int         = 60
    MERGE_THRESHOLD: float     = 0.78
    USE_CACHE: bool            = True
    MAX_SUBQUERIES: int        = 1
    CACHE_DIR: str             = ".cache"

    # ── Embedding model ──────────────────────────────────────────
    MODEL_NAME: str            = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int         = 384

    # ── Retrieval ────────────────────────────────────────────────
    MIN_CONTENT_LENGTH: int    = 200
    CONTENT_TRUNCATE_WEB: int  = 8000
    CONTENT_TRUNCATE_ARXIV: int = 12000
    SCRAPE_TIMEOUT: int        = 6

    # ── Text cleaner ─────────────────────────────────────────────
    MIN_LINE_WORDS: int        = 4
    MAX_LINE_CHARS: int        = 600
    MAX_SYMBOL_RATIO: float    = 0.50
    YEAR_UPPER_BOUND: int      = datetime.now().year

    # ── Source balancer ──────────────────────────────────────────
    MIN_ACADEMIC_RATIO: float  = 0.45
    MAX_SOURCE_RATIO: float    = 0.40
    MIN_ACADEMIC_FLOOR: int    = 2      # hard minimum if any academic docs exist

    # ── Claim extraction ─────────────────────────────────────────
    MIN_SENTENCE_WORDS: int    = 6
    MAX_SENTENCE_WORDS: int    = 80
    SENTENCE_RELEVANCE_THRESHOLD: float = 0.10
    MAX_SENTENCES_PER_DOC: int = 40

    # ── Heatmap ──────────────────────────────────────────────────
    ZONE_THRESHOLD: float      = 0.22

    # ── Knowledge gap detector ───────────────────────────────────
    COVERAGE_THRESHOLD: float  = 0.38

    # ── Evaluator ────────────────────────────────────────────────
    GROUNDEDNESS_THRESHOLD: float = 0.35

    # ── Evidence scorer ──────────────────────────────────────────
    W_CREDIBILITY: float       = 0.40
    W_SUPPORT: float           = 0.35
    W_DIVERSITY: float         = 0.15
    W_CONSISTENCY: float       = 0.10
    MAX_SUPPORT_CAP: int       = 5

    # ── Source credibility weights ────────────────────────────────
    SOURCE_CREDIBILITY: dict   = {
        "arxiv":            0.95,
        "semantic_scholar": 0.90,
        "wikipedia":        0.75,
        "web":              0.50,
    }

    # ── Summarizer (Ollama) ──────────────────────────────────────
    OLLAMA_URL: str            = "http://localhost:11434/api/generate"
    OLLAMA_MODEL: str          = "mistral"

    # ── Logging ──────────────────────────────────────────────────
    LOG_LEVEL: str             = "INFO"


CFG = _Config()
