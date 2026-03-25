"""
pipeline.py
Refactored research pipeline that yields structured progress events.

Used by both the CLI (main.py) and the web API (server.py).
Each yield is a dict with keys:
    stage    — pipeline step name
    progress — 0.0 to 1.0
    message  — human-readable status
    data     — optional payload (only on final result)
"""

import sys
import os
import warnings
import logging

# ── Suppress noisy warnings ───────────────────────────────────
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

logger = logging.getLogger("antigravity.pipeline")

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
from modules.summarizer      import generate_summary
from modules.evidence_scorer import score_all_claims
from modules.topic_clusterer import cluster_claims
from modules.evaluator       import evaluate
from modules.timeline        import build_timeline
from modules.heatmap         import build_heatmap
from modules.knowledge_gap_detector import detect_gaps


def _event(stage: str, progress: float, message: str, data=None) -> dict:
    """Build a pipeline event dict."""
    evt = {"stage": stage, "progress": round(progress, 2), "message": message}
    if data is not None:
        evt["data"] = data
    return evt


# Signal words that indicate a sentence contains findings
_SIGNAL_STEMS = {
    "because", "cause", "caused", "causes", "due to", "result",
    "lead", "leads", "reason", "hallucin", "generat",
    "predict", "train", "learn", "accura", "error", "incorrect",
    "false", "mislead", "fabricat", "confabul",
    "approach", "method", "technique", "strategy", "mitigat",
    "found", "show", "showed", "shown", "demonstrat", "reveal",
    "indicat", "suggest", "conclude",
    "model", "architectur", "attention", "token", "neural",
    "data", "dataset", "benchmark", "evaluat", "perform",
    "improved", "reduces", "increase", "decrease", "prevent",
    "challenge", "limitation", "problem", "issue", "risk",
}


def _extract_evidence_cards(top_docs: list[dict], query: str,
                            query_emb, max_items: int = 10) -> list[dict]:
    """Extract the most informative sentences from source documents.

    Each evidence card contains a real sentence from the source text,
    source metadata, and a confidence indicator.
    """
    import re
    import numpy as np

    query_lower = query.lower()
    query_words = set(re.findall(r'\b\w{3,}\b', query_lower))
    query_words -= {"the", "and", "for", "are", "how", "why", "what",
                    "does", "with", "that", "this", "from", "have"}

    SOURCE_CONFIDENCE = {
        "arxiv": ("High", "academic"),
        "semantic_scholar": ("High", "academic"),
        "wikipedia": ("Moderate", "encyclopedia"),
        "web": ("Moderate", "web"),
    }

    candidates: list[dict] = []
    seen: set[str] = set()

    for doc in top_docs[:12]:
        content = doc.get("content", "")
        sentences = re.split(r'(?<=[.!?])\s+', content[:5000])
        source_title = doc["title"]
        source_type  = doc.get("source", "web")
        source_year  = doc.get("year")
        source_url   = doc.get("url", "")
        conf_label, conf_type = SOURCE_CONFIDENCE.get(source_type, ("Moderate", "web"))

        for sent in sentences:
            sent = sent.strip()
            words = sent.split()

            if len(words) < 12 or len(words) > 60:
                continue

            key = sent[:50].lower()
            if key in seen:
                continue
            seen.add(key)

            sent_lower = sent.lower()

            # Skip boilerplate
            if any(p in sent_lower for p in [
                "click here", "subscribe", "cookie", "privacy policy",
                "terms of", "all rights reserved", "copyright",
                "see also", "external links", "references",
            ]):
                continue

            signal_score = sum(1 for w in _SIGNAL_STEMS if w in sent_lower)
            query_score = sum(2 for w in query_words if w in sent_lower)
            total_score = signal_score + query_score

            if total_score >= 3:
                candidates.append({
                    "sentence":    sent,
                    "source":      source_title,
                    "source_type": source_type,
                    "year":        source_year,
                    "url":         source_url,
                    "confidence":  conf_label,
                    "score":       total_score,
                })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    # Re-rank with embeddings for actual query relevance
    if candidates and len(candidates) > 3:
        top_cands  = candidates[:max_items * 2]
        cand_texts = [c["sentence"] for c in top_cands]
        cand_embs  = encode(cand_texts, normalize=True)
        sims       = np.dot(cand_embs, query_emb)

        for i, c in enumerate(top_cands):
            c["relevance"] = round(float(sims[i]), 3)
            c["final_score"] = c["score"] * 0.6 + c["relevance"] * 10 * 0.4

        top_cands.sort(key=lambda x: x["final_score"], reverse=True)
        result = top_cands[:max_items]
    else:
        result = candidates[:max_items]

    # Truncate long sentences for the frontend
    for item in result:
        if len(item["sentence"]) > 250:
            item["sentence"] = item["sentence"][:250] + "..."
        # Remove internal scoring fields
        item.pop("score", None)
        item.pop("final_score", None)

    return result


def run_pipeline(query: str, use_cache: bool = True):
    """Execute the full research pipeline, yielding progress events.

    Yields:
        dict — progress events during each stage
        dict — final event with stage="complete" and data=<full report>
    """
    import numpy as np

    yield _event("init", 0.0, f"Research Intelligence Engine v{__version__}")

    # ── Load model ────────────────────────────────────────────
    yield _event("model", 0.02, "Loading embedding model...")
    get_model()
    yield _event("model", 0.05, "Model ready.")

    # ── 1. (Query decomposition removed — original query used for accuracy)

    # ── 2. Cache check ────────────────────────────────────────
    store     = EmbeddingStore()
    cache_hit = False

    if use_cache and CFG.USE_CACHE:
        cache_hit = store.load(CFG.CACHE_DIR, query)
        if cache_hit:
            yield _event("cache", 0.30, f"Cache hit — {store.size} docs loaded.")

    # ── 3. Fetch ──────────────────────────────────────────────
    all_docs: list[dict] = []

    if not cache_hit:
        yield _event("fetch", 0.10, "Fetching documents from multiple sources...")

        from modules.retrieval import fetch_arxiv, fetch_academic_fallback
        yield _event("fetch", 0.14, "Fetching ArXiv papers...")
        arxiv_docs = fetch_arxiv(query, max_results=20)
        yield _event("fetch", 0.22, f"ArXiv: {len(arxiv_docs)} papers found.")

        if not arxiv_docs:
            yield _event("fetch", 0.23, "Trying academic fallback...")
            arxiv_docs = fetch_academic_fallback(query, max_results=10)
            yield _event("fetch", 0.25, f"Fallback: {len(arxiv_docs)} results.")

        all_docs.extend(arxiv_docs)

        # Fetch Wikipedia + Web using original query (no decomposition)
        yield _event("fetch", 0.28, f"Fetching Wikipedia & web sources...")
        web_docs = fetch_all_sources(query, skip_arxiv=True)
        all_docs.extend(web_docs)

        # Dedup
        seen: set[str] = set()
        unique: list[dict] = []
        for doc in all_docs:
            key = doc["title"].lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        all_docs = unique

        if not all_docs:
            yield _event("error", 1.0, "No documents found. Check your internet connection.",
                         data={"error": True})
            return

        # ── 4. Clean ──────────────────────────────────────────
        yield _event("clean", 0.38, f"Cleaning {len(all_docs)} documents...")
        before   = len(all_docs)
        all_docs = clean_all(all_docs)
        yield _event("clean", 0.42, f"{before} → {len(all_docs)} after cleaning.")

        # ── 5. Embed ──────────────────────────────────────────
        yield _event("embed", 0.44, f"Embedding {len(all_docs)} documents...")
        store.add_documents(all_docs)
        yield _event("embed", 0.50, f"Indexed {store.size} documents.")

        if use_cache and CFG.USE_CACHE:
            store.save(CFG.CACHE_DIR, query)

    # ── 6. Semantic search + source balancing ─────────────────
    yield _event("search", 0.52, "Running semantic search + source balancing...")
    candidates = store.search(query, top_k=min(40, store.size))
    top_docs   = balance_sources(candidates, query, total_k=CFG.TOP_DOCS_K)

    src_counts: dict[str, int] = {}
    for doc in top_docs:
        src_counts[doc["source"]] = src_counts.get(doc["source"], 0) + 1

    yield _event("search", 0.56, f"Selected {len(top_docs)} documents.",
                 data={"source_counts": src_counts})

    # ── Post-retrieval relevance gate ─────────────────────────
    query_emb_gate = encode([query], normalize=True)[0]
    doc_texts_gate = [d["content"][:500] for d in top_docs]
    doc_embs_gate  = encode(doc_texts_gate, normalize=True)
    doc_sims       = np.dot(doc_embs_gate, query_emb_gate)
    relevant_docs  = [d for d, sim in zip(top_docs, doc_sims) if sim >= 0.30]
    if len(relevant_docs) >= 3:
        dropped_docs = len(top_docs) - len(relevant_docs)
        top_docs = relevant_docs
        if dropped_docs > 0:
            # Recount sources
            src_counts = {}
            for doc in top_docs:
                src_counts[doc["source"]] = src_counts.get(doc["source"], 0) + 1
            yield _event("search", 0.57, f"Filtered {dropped_docs} off-topic docs. {len(top_docs)} remain.")

    # ── Build title → URL lookup + source type map ────────────
    url_map: dict[str, str] = {}
    source_type_map: dict[str, str] = {}
    for doc in top_docs:
        if doc.get("url"):
            url_map[doc["title"]] = doc["url"]
        source_type_map[doc["title"]] = doc.get("source", "web")

    # ── 7. Claim extraction ───────────────────────────────────
    yield _event("claims", 0.58, "Extracting claims...")

    query_emb  = encode([query], normalize=True)[0]
    extractor  = ClaimExtractor()
    extractor.set_query(query, query_emb)

    all_raw_claims: list[dict] = []
    for i, doc in enumerate(top_docs):
        raw = extractor.extract_claims(
            text         = doc["content"],
            source_title = doc["title"],
            source_year  = doc.get("year"),
            source_type  = doc.get("source", "web"),
        )
        # Attach source URL to each claim
        for claim in raw:
            claim["_source_url"] = doc.get("url", "")
        all_raw_claims.extend(raw)
        print(f"    [{doc.get('source','?')}] {doc['title'][:50]} → {len(raw)} claims")

    yield _event("claims", 0.66, f"Extracted {len(all_raw_claims)} claims.")

    if not all_raw_claims:
        yield _event("error", 1.0, "No claims extracted. Try a different query.",
                     data={"error": True})
        return

    # Quality gate
    claim_svo        = [f"{c['subject']} {c['relation']} {c['object']}" for c in all_raw_claims]
    claim_svo_embs   = encode(claim_svo, normalize=True)
    claim_topic_sims = np.dot(claim_svo_embs, query_emb)
    quality_claims   = [
        c for c, sim in zip(all_raw_claims, claim_topic_sims) if sim >= 0.15
    ]
    dropped = len(all_raw_claims) - len(quality_claims)
    all_raw_claims = quality_claims if quality_claims else all_raw_claims

    all_raw_claims.sort(key=lambda c: c.get("relevance", 0), reverse=True)
    top_k          = min(CFG.TOP_TRIPLES_K, len(all_raw_claims))
    all_raw_claims = all_raw_claims[:top_k]

    yield _event("claims", 0.70, f"Keeping top {top_k} claims (dropped {dropped} off-topic).")

    candidate_triples = [
        (
            f"{c['subject']} {c['relation']} {c['object']}",
            c,
            c["_source_title"],
        )
        for c in all_raw_claims
    ]

    # ── 8. Knowledge graph ────────────────────────────────────
    yield _event("graph", 0.72, "Building knowledge graph...")
    kg = KnowledgeGraph()
    for _, claim, source in candidate_triples:
        year = claim.get("_source_year")
        stype = source_type_map.get(source, "web")
        kg.build_from_claims([claim], source=source, year=year, source_type=stype)

    before = kg.graph.number_of_edges()
    kg.merge_similar_edges()
    after  = kg.graph.number_of_edges()
    yield _event("graph", 0.78, f"Graph: {before} → {after} edges after dedup.")

    # ── 9. Generate full report data ──────────────────────────
    yield _event("report", 0.80, "Generating report data...")

    graph_summary  = kg.get_consensus_summary()
    contradictions = graph_summary["contradictions"]
    claim_scores   = score_all_claims(kg, contradictions)
    clusters       = cluster_claims(kg)
    timeline       = build_timeline(kg, top_docs)
    heatmap_zones  = build_heatmap(kg, claim_scores, clusters=clusters, query=query)
    gap_analysis   = detect_gaps(query, kg, heatmap_zones, claim_scores)
    eval_results   = evaluate(query, top_docs, kg, claim_scores)

    yield _event("report", 0.88, "Extracting key evidence...")

    # ── Extract evidence sentences from source documents ──────
    import re
    evidence_cards = _extract_evidence_cards(top_docs, query, query_emb)

    yield _event("report", 0.92, "Generating summary...")
    summary_text   = generate_summary(query, graph_summary, top_docs,
                                       gap_info=gap_analysis)

    # ── Build scored claims list ──────────────────────────────
    # Also find matching original sentences for context
    claim_sentence_map: dict[str, str] = {}
    claim_url_map: dict[str, str] = {}
    for c in all_raw_claims:
        key = f"{c['subject'].lower()}|{c['object'].lower()}"
        if key not in claim_sentence_map and c.get("sentence"):
            claim_sentence_map[key] = c["sentence"]
        if key not in claim_url_map and c.get("_source_url"):
            claim_url_map[key] = c["_source_url"]

    scored_claims = sorted(
        [
            {
                "subject": u,
                "relation": d["relation"],
                "object": v,
                "score": claim_scores.get((u, v), {}).get("final", 0.0),
                "credibility": claim_scores.get((u, v), {}).get("credibility", 0.0),
                "support": claim_scores.get((u, v), {}).get("support", 0.0),
                "diversity": claim_scores.get((u, v), {}).get("diversity", 0.0),
                "consistency": claim_scores.get((u, v), {}).get("consistency", 0.0),
                "source_count": claim_scores.get((u, v), {}).get("source_count", 0),
                "sources": d.get("sources", []),
                "source_urls": [url_map.get(s, "") for s in d.get("sources", [])],
                "weight": d["weight"],
                "sentence": claim_sentence_map.get(f"{u.lower()}|{v.lower()}", ""),
            }
            for u, v, d in kg.graph.edges(data=True)
        ],
        key=lambda x: x["score"],
        reverse=True,
    )

    # ── Build sources list ────────────────────────────────────
    SOURCE_LABELS = {
        "arxiv": "ArXiv Papers",
        "semantic_scholar": "Semantic Scholar",
        "wikipedia": "Wikipedia",
        "web": "Web Articles",
    }
    sources_list = [
        {
            "index":  i + 1,
            "title":  doc["title"],
            "source": doc["source"],
            "label":  SOURCE_LABELS.get(doc["source"], doc["source"].upper()),
            "year":   doc.get("year"),
            "url":    doc.get("url", ""),
        }
        for i, doc in enumerate(top_docs)
    ]

    # ── Key concepts ──────────────────────────────────────────
    top_entities = kg.rank_entities(top_n=8)
    max_score    = top_entities[0][1] if top_entities else 1
    key_concepts = [
        {"entity": ent, "score": round(score, 3), "ratio": round(score / max(max_score, 0.001), 3)}
        for ent, score in top_entities
    ]

    # ── Full graph edges ──────────────────────────────────────
    full_graph = [
        {
            "subject": u,
            "relation": d["relation"],
            "object": v,
            "weight": d["weight"],
            "score": round(claim_scores.get((u, v), {}).get("final", 0.0), 3),
        }
        for u, v, d in sorted(kg.graph.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
    ]

    # ── Recommended reads (top 3 by source diversity) ─────────
    SOURCE_LABELS_FULL = {
        "arxiv": "ArXiv Paper",
        "semantic_scholar": "Research Paper",
        "wikipedia": "Wikipedia",
        "web": "Web Article",
    }
    seen_types: set[str] = set()
    recommended_reads: list[dict] = []
    for doc in top_docs:
        stype = doc.get("source", "web")
        if len(recommended_reads) < 5:
            recommended_reads.append({
                "title":  doc["title"],
                "source": doc["source"],
                "label":  SOURCE_LABELS_FULL.get(doc["source"], "Source"),
                "year":   doc.get("year"),
                "url":    doc.get("url", ""),
                "snippet": doc.get("content", "")[:250].replace("\n", " ").strip(),
            })
            seen_types.add(stype)
        elif stype not in seen_types and len(recommended_reads) < 8:
            recommended_reads.append({
                "title":  doc["title"],
                "source": doc["source"],
                "label":  SOURCE_LABELS_FULL.get(doc["source"], "Source"),
                "year":   doc.get("year"),
                "url":    doc.get("url", ""),
                "snippet": doc.get("content", "")[:250].replace("\n", " ").strip(),
            })
            seen_types.add(stype)

    # ── Assemble final report ─────────────────────────────────
    report = {
        "query": query,
        "version": __version__,
        "summary": summary_text,
        "sources": sources_list,
        "source_counts": src_counts,
        "source_urls": url_map,
        "graph_stats": {
            "nodes": graph_summary["node_count"],
            "edges": graph_summary["edge_count"],
            "multi_source": sum(1 for _, _, d in kg.graph.edges(data=True) if d["weight"] > 1),
        },
        "scored_claims": scored_claims[:20],
        "key_concepts": key_concepts,
        "clusters": clusters,
        "contradictions": contradictions,
        "timeline": timeline,
        "heatmap": heatmap_zones,
        "gaps": gap_analysis,
        "evaluation": eval_results,
        "full_graph": full_graph,
        "recommended_reads": recommended_reads,
        "evidence_cards": evidence_cards,
        "doc_count": len(top_docs),
        "claim_count": len(all_raw_claims),
    }

    yield _event("complete", 1.0, "Research complete.", data=report)
