"""
main.py  —  Research Intelligence Engine  v9

Changes from v8:
  - Centralised configuration (modules/config.py)
  - Shared spaCy singleton (modules/shared_nlp.py)
  - Proper Python logging framework
  - JSON-based cache (no more pickle)
  - SHA-256 cache keys
  - Structured contradiction data (no display-string parsing)
  - Proper URL blocking via urlparse
  - Dynamic year-range upper bound
  - Dead code removed, full docstrings throughout
"""

import sys
import os
import warnings
import logging

# ── Suppress noisy warnings before any imports ────────────────
os.environ["TOKENIZERS_PARALLELISM"]        = "false"
os.environ["TRANSFORMERS_VERBOSITY"]        = "error"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HUGGINGFACE_HUB_VERBOSITY"]     = "error"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*GuessedAtParserWarning.*")
warnings.filterwarnings("ignore", message=".*BertModel.*")
warnings.filterwarnings("ignore", message=".*unauthenticated.*")
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

# ── Logging setup ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("antigravity")

# ── Project imports ───────────────────────────────────────────
from modules import __version__
from modules.config          import CFG
from modules.shared_model    import get_model, encode
from modules.retrieval       import fetch_all_sources
# query_decomposer removed — using original query directly for accuracy
from modules.text_cleaner    import clean_all
from modules.embedding_store import EmbeddingStore
from modules.source_balancer import balance_sources
from modules.claim_extraction import ClaimExtractor
from modules.graph_builder   import KnowledgeGraph
from modules.report_generator import generate_report


def run(query: str, use_cache: bool = True) -> None:
    """Execute the full research pipeline for a given query."""
    print("\n" + "═" * 65)
    print(f"  Research Intelligence Engine  v{__version__}")
    print(f'  Query: "{query}"')
    print("═" * 65)

    print("\n  Loading embedding model...")
    get_model()
    print("  Model ready.\n")

    # ── 1. (Query decomposition removed — using original query for accuracy)

    # ── 2. Cache check ────────────────────────────────────────
    store     = EmbeddingStore()
    cache_hit = False

    if use_cache and CFG.USE_CACHE:
        cache_hit = store.load(CFG.CACHE_DIR, query)
        if cache_hit:
            print(f"\n[2-4/7] Cache hit — {store.size} docs loaded instantly.")

    # ── 3. Fetch ──────────────────────────────────────────────
    all_docs: list[dict] = []

    if not cache_hit:
        print("\n[2/7] Fetching documents...")

        from modules.retrieval import fetch_arxiv, fetch_academic_fallback
        print("  → Fetching from ArXiv...")
        arxiv_docs = fetch_arxiv(query, max_results=20)
        print(f"     {len(arxiv_docs)} papers found")

        if not arxiv_docs:
            print("  → ArXiv returned 0 — trying academic fallback via DuckDuckGo...")
            arxiv_docs = fetch_academic_fallback(query, max_results=10)
            print(f"     {len(arxiv_docs)} academic results via fallback")

        all_docs.extend(arxiv_docs)

        # Wikipedia + Web — use original query directly for accuracy
        print("  → Fetching Wikipedia & web sources...")
        web_docs = fetch_all_sources(query, skip_arxiv=True)
        all_docs.extend(web_docs)

        # Dedup across all batches
        seen: set[str] = set()
        unique: list[dict] = []
        for doc in all_docs:
            key = doc["title"].lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        all_docs = unique

        if not all_docs:
            print("\n  ✗ No documents found. Check your internet connection.")
            return

        # ── 3. Clean ──────────────────────────────────────────
        print(f"\n[3/7] Cleaning {len(all_docs)} documents...")
        before   = len(all_docs)
        all_docs = clean_all(all_docs)
        print(f"  {before} → {len(all_docs)} after cleaning")

        if len(all_docs) < 5:
            print("  ⚠ Warning: very few documents survived cleaning.")
            print("    Try running with --no-cache and a broader query.")

        # ── 4. Embed ──────────────────────────────────────────
        print(f"\n[4/7] Embedding {len(all_docs)} documents...")
        store.add_documents(all_docs)
        print(f"  Indexed {store.size} documents")

        if use_cache and CFG.USE_CACHE:
            store.save(CFG.CACHE_DIR, query)
            print("  Saved to cache.")

    # ── 5. Source-balanced semantic search ────────────────────
    print(f"\n[5/7] Semantic search + source balancing...")
    candidates = store.search(query, top_k=min(40, store.size))
    top_docs   = balance_sources(
        candidates, query, total_k=CFG.TOP_DOCS_K,
    )

    src_counts: dict[str, int] = {}
    for doc in top_docs:
        src_counts[doc["source"]] = src_counts.get(doc["source"], 0) + 1
    for src, n in src_counts.items():
        print(f"  {src:<20} {n} doc(s)")

    # ── 6. Claim extraction (sentence-level) ─────────────────
    print(f"\n[6/7] Extracting claims...")

    query_emb  = encode([query], normalize=True)[0]
    extractor  = ClaimExtractor()
    extractor.set_query(query, query_emb)

    all_raw_claims: list[dict] = []
    for doc in top_docs:
        raw = extractor.extract_claims(
            text         = doc["content"],
            source_title = doc["title"],
            source_year  = doc.get("year"),
            source_type  = doc.get("source", "web"),
        )
        all_raw_claims.extend(raw)

    print(f"  Extracted {len(all_raw_claims)} relevant claims "
          f"(sentence-level selection)")

    if not all_raw_claims:
        print("\n  ✗ No claims extracted. Try --no-cache or a different query.")
        return

    # ── Claim quality gate: drop claims not about the topic ──
    import numpy as np
    claim_svo          = [f"{c['subject']} {c['relation']} {c['object']}" for c in all_raw_claims]
    claim_svo_embs     = encode(claim_svo, normalize=True)
    claim_topic_sims   = np.dot(claim_svo_embs, query_emb)
    quality_claims     = [
        c for c, sim in zip(all_raw_claims, claim_topic_sims) if sim >= 0.20
    ]
    dropped = len(all_raw_claims) - len(quality_claims)
    if dropped > 0:
        print(f"  Quality gate: dropped {dropped} off-topic claims")
    all_raw_claims = quality_claims if quality_claims else all_raw_claims

    # Rank by sentence relevance score
    all_raw_claims.sort(key=lambda c: c.get("relevance", 0), reverse=True)
    top_k          = min(CFG.TOP_TRIPLES_K, len(all_raw_claims))
    all_raw_claims = all_raw_claims[:top_k]
    print(f"  Keeping top {top_k}")

    # Build candidate_triples in format expected by graph builder
    candidate_triples = [
        (
            f"{c['subject']} {c['relation']} {c['object']}",
            c,
            c["_source_title"],
        )
        for c in all_raw_claims
    ]

    # ── 7. Knowledge graph ────────────────────────────────────
    print(f"\n[7/7] Building knowledge graph...")
    kg = KnowledgeGraph()
    for _, claim, source in candidate_triples:
        year = claim.get("_source_year")
        kg.build_from_claims([claim], source=source, year=year)

    before = kg.graph.number_of_edges()
    kg.merge_similar_edges()
    after  = kg.graph.number_of_edges()
    print(f"  Edges: {before} → {after} after deduplication")

    generate_report(query, kg, top_docs)


if __name__ == "__main__":
    # Handle flags passed via command line args
    no_cache = "--no-cache" in sys.argv
    cli_args = [a for a in sys.argv[1:] if not a.startswith("--")]

    if cli_args:
        query = " ".join(cli_args)
    else:
        print(f"\n  Research Intelligence Engine  v{__version__}")
        print("  " + "─" * 40)
        print("  ★  Timeline  |  Heatmap  |  Knowledge Gaps")
        print("  Tip: pass --no-cache to force a fresh fetch")
        print('       e.g.  python main.py "your query" --no-cache\n')
        raw = input("  Enter your research topic: ").strip()
        if not raw:
            sys.exit(0)

        tokens   = raw.split()
        flags    = [t for t in tokens if t.startswith("--")]
        query    = " ".join(t for t in tokens if not t.startswith("--")).strip()

        if "--no-cache" in flags:
            no_cache = True

        if not query:
            print("  No query entered. Exiting.")
            sys.exit(0)

    run(query, use_cache=not no_cache)