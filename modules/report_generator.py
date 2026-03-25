"""
report_generator.py
Human-first structured CLI research report.

Section order (designed for the reader):
  1. Hero Summary — direct answer to the query
  2. Evidence Cards — key findings from actual document sentences
  3. Research Timeline — how understanding evolved
  4. Coverage Heatmap — which areas are well-covered
  5. Expert Disagreements — where sources diverge
  6. Research Roadmap — what's still unanswered
  7. What To Read Next — recommended sources
  8. Debug / Advanced — technical metrics at bottom
"""

import logging
import re

from modules.graph_builder          import KnowledgeGraph
from modules.summarizer             import generate_summary
from modules.evidence_scorer        import score_all_claims
from modules.topic_clusterer        import cluster_claims
from modules.evaluator              import evaluate
from modules.timeline               import build_timeline, render_timeline
from modules.heatmap                import build_heatmap, render_heatmap
from modules.knowledge_gap_detector import detect_gaps, render_gaps
from modules.shared_model           import encode

logger = logging.getLogger(__name__)

DIVIDER = "─" * 65
THICK   = "═" * 65
SECTION = "·" * 65


def generate_report(query: str, kg: KnowledgeGraph,
                    top_docs: list[dict]) -> None:
    """Generate and print the full research report to stdout."""

    # ── Pre-compute everything once ───────────────────────────
    graph_summary  = kg.get_consensus_summary()
    contradictions = graph_summary["contradictions"]
    claim_scores   = score_all_claims(kg, contradictions)
    clusters       = cluster_claims(kg)
    timeline       = build_timeline(kg, top_docs)
    heatmap_zones  = build_heatmap(kg, claim_scores, clusters=clusters)
    gaps           = detect_gaps(query, kg, heatmap_zones, claim_scores)
    eval_results   = evaluate(query, top_docs, kg, claim_scores)

    # Build scored claims with original sentences
    scored = _build_scored_claims(kg, claim_scores, top_docs)

    # Extract key evidence sentences directly from documents
    evidence_items = _extract_evidence_from_docs(top_docs, query)

    # ── Report header ─────────────────────────────────────────
    print(f"\n{THICK}")
    print(f"  RESEARCH REPORT")
    print(f'  Query : "{query}"')
    print(THICK)

    # ═══════════════════════════════════════════════════════════
    #  1. HERO SUMMARY
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'━' * 65}")
    print(f"  📋  ANSWER")
    print(f"{'━' * 65}")
    summary = generate_summary(query, graph_summary, top_docs, gap_info=gaps)
    print()
    for line in summary.split("\n"):
        print(f"  {line}")
    print()

    # ═══════════════════════════════════════════════════════════
    #  2. EVIDENCE CARDS — sentences from actual documents
    # ═══════════════════════════════════════════════════════════
    print(f"{SECTION}")
    print(f"  💡  KEY EVIDENCE")
    print(SECTION)
    _render_evidence_cards(evidence_items, scored)

    # ═══════════════════════════════════════════════════════════
    #  3. RESEARCH TIMELINE
    # ═══════════════════════════════════════════════════════════
    print(f"\n{SECTION}")
    print(f"  📅  HOW UNDERSTANDING EVOLVED")
    print(SECTION)
    render_timeline(timeline)

    # ═══════════════════════════════════════════════════════════
    #  4. TOPIC COVERAGE HEATMAP
    # ═══════════════════════════════════════════════════════════
    print(f"{SECTION}")
    print(f"  🔥  RESEARCH COVERAGE")
    print(SECTION)
    render_heatmap(heatmap_zones)

    # ═══════════════════════════════════════════════════════════
    #  5. EXPERT DISAGREEMENTS
    # ═══════════════════════════════════════════════════════════
    print(f"{SECTION}")
    print(f"  ⚖️   WHERE EXPERTS DIVERGE")
    print(SECTION)
    _render_disagreements(contradictions, kg)

    # ═══════════════════════════════════════════════════════════
    #  6. RESEARCH ROADMAP
    # ═══════════════════════════════════════════════════════════
    print(f"\n{SECTION}")
    print(f"  🧭  RESEARCH ROADMAP")
    print(f"  What questions remain open in the literature.")
    print(SECTION)
    render_gaps(gaps)

    # ═══════════════════════════════════════════════════════════
    #  7. WHAT TO READ NEXT
    # ═══════════════════════════════════════════════════════════
    print(f"{SECTION}")
    print(f"  📚  RECOMMENDED READING")
    print(SECTION)
    _render_recommended_reads(top_docs, query)

    # ═══════════════════════════════════════════════════════════
    #  8. DEBUG / ADVANCED
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'─' * 65}")
    print(f"  ⚙️   TECHNICAL DETAILS  (debug)")
    print(f"{'─' * 65}")
    _render_debug_section(kg, graph_summary, claim_scores, eval_results,
                          scored, top_docs)

    print(f"\n{THICK}")
    print(f"  END OF REPORT")
    print(THICK)


# ══════════════════════════════════════════════════════════════
#  EVIDENCE EXTRACTION — pull real sentences from documents
# ══════════════════════════════════════════════════════════════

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


def _extract_evidence_from_docs(top_docs: list[dict],
                                query: str,
                                max_items: int = 8) -> list[dict]:
    """Extract the most informative sentences from source documents.

    Rank by a combination of:
    - Query-word overlap (are we talking about the right thing?)
    - Signal-word density (is this a real finding?)
    - Sentence length (not too short, not too long)
    """
    import numpy as np

    query_lower = query.lower()
    query_words = set(re.findall(r'\b\w{3,}\b', query_lower))
    # Remove very common words
    query_words -= {"the", "and", "for", "are", "how", "why", "what",
                    "does", "with", "that", "this", "from", "have"}

    candidates: list[dict] = []
    seen: set[str] = set()

    for doc in top_docs[:10]:
        content = doc.get("content", "")
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', content[:12000])
        source_title = doc["title"]
        source_type  = doc.get("source", "web")
        source_year  = doc.get("year")

        for sent in sentences:
            sent = sent.strip()
            words = sent.split()

            # Length filter
            if len(words) < 12 or len(words) > 60:
                continue

            # Dedup
            key = sent[:50].lower()
            if key in seen:
                continue
            seen.add(key)

            sent_lower = sent.lower()

            # Score: signal words
            signal_score = sum(1 for w in _SIGNAL_STEMS if w in sent_lower)

            # Score: query word overlap
            query_score = sum(2 for w in query_words if w in sent_lower)

            # Penalty for boilerplate
            if any(p in sent_lower for p in [
                "click here", "subscribe", "cookie", "privacy policy",
                "terms of", "all rights reserved", "copyright",
                "see also", "external links", "references",
            ]):
                continue

            total_score = signal_score + query_score
            if total_score >= 3:
                candidates.append({
                    "sentence":    sent,
                    "source":      source_title,
                    "source_type": source_type,
                    "year":        source_year,
                    "score":       total_score,
                })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    # Use embeddings to re-rank top candidates by actual query relevance
    if candidates and len(candidates) > 3:
        top_cands   = candidates[:max_items * 2]
        cand_texts  = [c["sentence"] for c in top_cands]
        cand_embs   = encode(cand_texts, normalize=True)
        q_emb       = encode([query], normalize=True)[0]
        sims        = np.dot(cand_embs, q_emb)

        for i, c in enumerate(top_cands):
            c["relevance"] = float(sims[i])
            # Combined score: 60% heuristic + 40% embedding similarity
            c["final_score"] = c["score"] * 0.6 + c["relevance"] * 10 * 0.4

        top_cands.sort(key=lambda x: x["final_score"], reverse=True)
        return top_cands[:max_items]

    return candidates[:max_items]


def _confidence_for_source(source_type: str) -> tuple[str, str]:
    """Return (label, icon) based on source type credibility."""
    if source_type in ("arxiv", "semantic_scholar"):
        return "High", "🟢"
    elif source_type == "wikipedia":
        return "Moderate", "🟡"
    else:
        return "Moderate", "🟡"


def _render_evidence_cards(evidence_items: list[dict],
                           scored_claims: list[dict]) -> None:
    """Render evidence cards from extracted sentences.

    Each card shows:
    - A real sentence from the source (not SVO triples)
    - The source name and year
    - A confidence indicator based on source type
    """
    print()

    if not evidence_items:
        # Fall back to claim-based cards if no sentences extracted
        if scored_claims:
            for claim in scored_claims[:5]:
                subj = claim["subject"].capitalize()
                rel  = claim["relation"]
                obj  = claim["object"]
                src_name = claim["sources"][0][:55] if claim["sources"] else "unknown"
                print(f"  🟡 {subj} {rel} {obj}")
                print(f"     ──── Source: {src_name}")
                print()
        else:
            print("  No evidence to display.\n")
        return

    for item in evidence_items:
        conf_label, icon = _confidence_for_source(item.get("source_type", "web"))
        src_name = item["source"][:55]
        year_str = f" ({item['year']})" if item.get("year") else ""

        # Truncate sentence if very long but keep it readable
        sentence = item["sentence"]
        if len(sentence) > 350:
            sentence = sentence[:350] + "..."

        print(f"  {icon} {sentence}")
        print(f"     ──── {src_name}{year_str}  ·  Confidence: {conf_label}")
        print()

    print()


def _render_disagreements(contradictions: list[dict],
                          kg: KnowledgeGraph) -> None:
    """Render expert disagreement section."""
    print()
    if contradictions:
        print(f"  ⚠  {len(contradictions)} point(s) of disagreement:\n")
        for i, c in enumerate(contradictions, 1):
            src_a = c["sources_a"][0][:45] if c["sources_a"] else "Source A"
            src_b = c["sources_b"][0][:45] if c["sources_b"] else "Source B"

            print(f"  #{i}")
            print(f"  {src_a} suggests:")
            print(f"    {c['subject_a']} {c['relation_a']} {c['object_a']}")
            print(f"  {src_b} suggests:")
            print(f"    {c['subject_b']} {c['relation_b']} {c['object_b']}")
            conf = c.get("confidence", 0)
            print(f"  Similarity: {conf:.0%}")
            print()
    else:
        # Show emphasis differences
        source_focus: dict[str, list[str]] = {}
        for u, v, d in kg.graph.edges(data=True):
            for src in d.get("sources", []):
                focus = f"{u} {d['relation']} {v}"
                source_focus.setdefault(src, []).append(focus)

        if len(source_focus) >= 2:
            print("  No direct contradictions, but sources differ in emphasis:\n")
            sorted_sources = sorted(source_focus.items(),
                                     key=lambda x: len(x[1]), reverse=True)
            for src, claims in sorted_sources[:3]:
                name = src[:50]
                top_claim = claims[0] if claims else "general overview"
                print(f"  • {name}")
                print(f"    emphasises: {top_claim[:65]}")
            print()
        else:
            print("  Sources are in general agreement on this topic.\n")


def _render_recommended_reads(top_docs: list[dict], query: str) -> None:
    """Render recommended reading — top 3 most relevant sources."""
    if not top_docs:
        print("  No sources to recommend.\n")
        return

    import numpy as np

    SOURCE_LABELS = {
        "arxiv": "📄 Research Paper",
        "semantic_scholar": "📄 Research Paper",
        "wikipedia": "📖 Wikipedia",
        "web": "🌐 Web Article",
    }

    # Rank by relevance to the query
    doc_texts = [d["content"][:500] for d in top_docs]
    doc_embs  = encode(doc_texts, normalize=True)
    q_emb     = encode([query], normalize=True)[0]
    sims      = np.dot(doc_embs, q_emb)

    ranked = sorted(zip(top_docs, sims), key=lambda x: x[1], reverse=True)

    print()
    for i, (doc, sim) in enumerate(ranked[:3], 1):
        tag  = SOURCE_LABELS.get(doc["source"], "📄 Source")
        year = f" ({doc['year']})" if doc.get("year") else ""
        url  = doc.get("url", "")

        # Extract a useful snippet
        content = doc.get("content", "")
        snippet = _get_best_snippet(content, query)

        print(f"  {i}. {tag}  {doc['title'][:60]}{year}")
        if snippet:
            print(f"     \"{snippet}\"")
        if url:
            print(f"     🔗 {url}")
        print()


def _get_best_snippet(content: str, query: str, max_len: int = 130) -> str:
    """Extract the most relevant snippet from document content."""
    if not content:
        return ""

    query_words = set(re.findall(r'\b\w{4,}\b', query.lower()))
    sentences = re.split(r'(?<=[.!?])\s+', content[:8000])

    best_sent  = ""
    best_score = 0

    for sent in sentences:
        sent = sent.strip()
        words = sent.split()
        if len(words) < 8 or len(words) > 40:
            continue

        sent_lower = sent.lower()
        score = sum(1 for w in query_words if w in sent_lower)
        if score > best_score:
            best_score = score
            best_sent  = sent

    if not best_sent:
        # Fall back to first decent sentence
        for sent in sentences:
            sent = sent.strip()
            if len(sent.split()) >= 10:
                best_sent = sent
                break

    if len(best_sent) > max_len:
        best_sent = best_sent[:max_len] + "..."

    return best_sent


def _build_scored_claims(kg: KnowledgeGraph, claim_scores: dict,
                         top_docs: list[dict]) -> list[dict]:
    """Build a list of scored claims sorted by evidence score."""
    url_map: dict[str, str] = {}
    for doc in top_docs:
        if doc.get("url"):
            url_map[doc["title"]] = doc["url"]

    scored = []
    for u, v, d in kg.graph.edges(data=True):
        sc = claim_scores.get((u, v), {})
        scored.append({
            "subject":      u,
            "relation":     d["relation"],
            "object":       v,
            "score":        sc.get("final", 0.0),
            "source_count": sc.get("source_count", 0),
            "weight":       d["weight"],
            "sources":      d.get("sources", []),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


def _render_debug_section(kg: KnowledgeGraph, graph_summary: dict,
                          claim_scores: dict, eval_results: dict,
                          scored_claims: list[dict],
                          top_docs: list[dict]) -> None:
    """Render the debug section at the bottom."""

    # Graph stats
    multi = sum(1 for _, _, d in kg.graph.edges(data=True) if d["weight"] > 1)
    print(f"\n  Graph: {graph_summary['node_count']} nodes, "
          f"{graph_summary['edge_count']} edges, "
          f"{multi} multi-source edges")

    # Sources summary
    src_counts: dict[str, int] = {}
    for doc in top_docs:
        s = doc.get("source", "unknown")
        src_counts[s] = src_counts.get(s, 0) + 1
    src_str = ", ".join(f"{k}={v}" for k, v in src_counts.items())
    print(f"  Sources: {len(top_docs)} docs ({src_str})")

    # RAGAS-style eval scores
    overall = eval_results["overall"]
    print(f"\n  Quality Scores (RAGAS-inspired):")
    print(f"  Overall: {overall:.3f}")

    for key, label in [
        ("retrieval_relevance", "Retrieval Relevance"),
        ("claim_groundedness",  "Claim Groundedness"),
        ("source_coverage",     "Source Coverage"),
        ("graph_density",       "Graph Density"),
        ("claim_confidence",    "Claim Confidence"),
    ]:
        m = eval_results[key]
        bar = _bar(m["score"], 15)
        print(f"    {label:<22} {m['score']:.3f}  {bar}  [{m['verdict']}]")

    # Top claims (raw)
    if scored_claims:
        print(f"\n  Top claims (raw SVO triples):")
        for claim in scored_claims[:5]:
            print(f"    [{claim['score']:.3f}] {claim['subject']:<25} "
                  f"──[{claim['relation']:<10}]──▶ {claim['object']:<25} "
                  f"(w={claim['weight']})")

    print()


def _bar(score: float, width: int = 20) -> str:
    """Render a visual progress bar."""
    filled = int(score * width)
    char   = "█" if score >= 0.6 else ("▓" if score >= 0.35 else "░")
    return char * filled + "░" * (width - filled)