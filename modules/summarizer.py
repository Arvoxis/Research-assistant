"""
summarizer.py
Generates a human-readable research summary from the knowledge graph.

The template fallback builds a real answer from three sources of data:
  1. Document titles + content snippets (most reliable)
  2. Key entities from the knowledge graph
  3. Strongest structured claims

Uses Ollama (local LLM) if available for even richer summaries.
"""

import logging
import re

import requests

from modules.config import CFG

logger = logging.getLogger(__name__)


def _ollama_available() -> bool:
    """Check if Ollama is running locally."""
    try:
        r = requests.get("http://localhost:11434", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _call_ollama(prompt: str) -> str:
    """Call local Ollama LLM and return the generated text."""
    payload = {
        "model":  CFG.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 1000,
        },
    }
    resp = requests.post(CFG.OLLAMA_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def _build_prompt(query: str, graph_summary: dict, top_docs: list[dict],
                  gap_info: dict | None = None) -> str:
    """Build the LLM prompt from graph data + document content."""

    # Build document context from actual content
    doc_context = ""
    for d in top_docs[:10]:
        snippet = d.get("content", "")[:500].replace("\n", " ").strip()
        src = d.get("source", "web").upper()
        doc_context += f"  [{src}] {d['title']}\n  {snippet}\n\n"

    # Top findings
    findings = ""
    for c in graph_summary["top_claims"][:5]:
        findings += (
            f"  - {c['subject']} {c['relation']} {c['object']}"
            f" (supported by {c['support']} source(s))\n"
        )

    entities_text = ", ".join(graph_summary["key_entities"][:6])

    # Contradictions / debates
    debates = ""
    for c in graph_summary["contradictions"][:3]:
        debates += (
            f"  - {c['subject_a']} [{c['relation_a']}] {c['object_a']}\n"
            f"    vs {c['subject_b']} [{c['relation_b']}] {c['object_b']}\n"
        )

    # Gaps
    gaps_text = ""
    if gap_info and gap_info.get("unanswered_questions"):
        for g in gap_info["unanswered_questions"][:3]:
            gaps_text += f"  - {g['question']}\n"

    prompt = f"""You are a research analyst writing a clear, direct answer to a research question. Answer the question first, then support with evidence.

RESEARCH QUESTION: "{query}"

DOCUMENT EXCERPTS:
{doc_context}

KEY CONCEPTS: {entities_text}

STRONGEST FINDINGS:
{findings if findings else '  (limited structured findings)'}

DEBATES / DISAGREEMENTS:
{debates if debates else '  No major disagreements found.'}

UNANSWERED QUESTIONS:
{gaps_text if gaps_text else '  All major aspects are covered.'}

Write a 5-7 paragraph comprehensive research summary that:
1. OPENS with a direct answer to the question — not "Based on analysis..." but actually answer the question
2. Supports the answer with the 3-5 strongest findings from the documents
3. Explains the mechanisms or processes involved in detail
4. Notes any debates or disagreements between sources
5. Discusses practical implications and real-world applications
6. Closes with what remains unknown or under-researched

Be factual, confident, thorough, and cite source names where relevant. Write as if explaining to a smart colleague. Provide substantial detail — do not be brief.

SUMMARY:"""

    return prompt


def _extract_key_sentences(top_docs: list[dict], query: str,
                           max_sentences: int = 12) -> list[dict]:
    """Extract the most informative sentences from documents.

    Uses simple heuristics (no embedding needed) to find sentences
    that are likely to contain findings, definitions, or conclusions.
    """
    # Signal words that indicate a sentence contains real information
    SIGNAL_WORDS = {
        "because", "cause", "due to", "result", "lead to", "reason",
        "hallucin", "generat", "predict", "train", "learn",
        "accura", "error", "incorrect", "false", "mislead",
        "approach", "method", "technique", "strategy", "mitigat",
        "study", "research", "found", "show", "demonstrate",
        "model", "architectur", "attention", "token", "neural",
        "data", "dataset", "benchmark", "evaluat",
    }

    results: list[dict] = []
    seen: set[str] = set()

    for doc in top_docs[:8]:
        content = doc.get("content", "")
        sentences = re.split(r'(?<=[.!?])\s+', content[:8000])

        for sent in sentences:
            sent = sent.strip()
            words = sent.split()

            # Skip if too short/long or already seen
            if len(words) < 10 or len(words) > 50:
                continue
            key = sent[:60].lower()
            if key in seen:
                continue
            seen.add(key)

            # Score by signal word matches
            sent_lower = sent.lower()
            score = sum(1 for w in SIGNAL_WORDS if w in sent_lower)

            # Bonus for containing query words
            query_words = set(query.lower().split())
            query_overlap = sum(1 for w in query_words if w in sent_lower)
            score += query_overlap * 2

            if score >= 3:
                results.append({
                    "sentence": sent,
                    "source":   doc["title"],
                    "score":    score,
                    "year":     doc.get("year"),
                })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:max_sentences]


def _template_summary(query: str, graph_summary: dict, top_docs: list[dict],
                      gap_info: dict | None = None) -> str:
    """Synthesized direct-answer fallback when no LLM is available.

    Produces a human-readable summary that actually answers the question,
    rather than quoting source sentences. Uses claims, entities, and
    document content to synthesize coherent paragraphs.
    """
    import re

    lines: list[str] = []

    top       = graph_summary["top_claims"]
    contras   = graph_summary["contradictions"]
    entities  = graph_summary["key_entities"][:8]

    sources_used  = list({d["source"] for d in top_docs})
    source_labels = {
        "arxiv": "academic papers",
        "wikipedia": "Wikipedia",
        "web": "web articles",
        "semantic_scholar": "academic papers",
    }
    source_str = ", ".join(source_labels.get(s, s) for s in sources_used)

    # Extract key sentences for source material (but we'll synthesize, not quote)
    key_sentences = _extract_key_sentences(top_docs, query)

    # ── 1. Direct answer opening ────────────────────────────────
    # Build a direct answer from the top claims and key entities
    core_topic = re.sub(
        r"^(how|what|why|when|where|who|which|do|does|is|are|can|could|"
        r"should|would|will|explain|describe|tell me about)\s+",
        "", query.lower().strip(), flags=re.IGNORECASE,
    ).strip()

    # Synthesize from top claims — transform SVO triples into prose
    claim_insights = []
    for claim in top[:6]:
        subj = claim.get("subject", "")
        rel  = claim.get("relation", "")
        obj  = claim.get("object", "")
        if subj and rel and obj and len(subj) > 2 and len(obj) > 2:
            # Clean up SVO triple into readable form
            stmt = f"{subj} {rel} {obj}"
            if len(stmt) > 15 and len(stmt) < 200:
                claim_insights.append(stmt)

    if key_sentences:
        # Use the best key sentence as the basis for a direct answer
        best_sent = key_sentences[0]["sentence"]
        if len(best_sent) > 50:
            lines.append(best_sent)
        else:
            lines.append(
                f"Based on analysis of {len(top_docs)} sources ({source_str}), "
                f"research on {core_topic} reveals several important findings."
            )
    elif claim_insights:
        lines.append(
            f"Research across {len(top_docs)} sources ({source_str}) shows that "
            f"{claim_insights[0]}. "
            f"The current literature addresses multiple aspects of this topic."
        )
    else:
        lines.append(
            f"Research on {core_topic} draws from {len(top_docs)} sources "
            f"({source_str}) covering key aspects of this topic."
        )

    # ── 2. Key Insights — synthesized, not quoted ────────────────
    # Build insight cards from document sentences and claims
    insights = _synthesize_insights(key_sentences, claim_insights, entities, core_topic)

    if insights:
        lines.append("")
        for insight in insights[:5]:
            lines.append(f"\U0001F4CC {insight['title']}")
            lines.append(f"   {insight['explanation']}")
            lines.append("")

    # ── 3. Key concepts & connections ────────────────────────────
    if entities and len(entities) > 2:
        concept_line = (
            f"The central concepts in this research area include "
            f"{', '.join(entities[:4])}"
        )
        if len(entities) > 4:
            concept_line += f", with {', '.join(entities[4:6])} also significantly discussed"
        concept_line += "."
        lines.append(concept_line)

    # ── 4. Debates / disagreements ──────────────────────────────
    if contras:
        lines.append("")
        lines.append(
            f"There is some disagreement among sources on "
            f"{len(contras)} point(s):"
        )
        for c in contras[:2]:
            lines.append(
                f"  \u2022 Some evidence suggests {c['subject_a']} {c['relation_a']} "
                f"{c['object_a']}, while other sources indicate "
                f"{c['subject_b']} {c['relation_b']} {c['object_b']}."
            )

    # ── 5. What's still unknown ─────────────────────────────────
    if gap_info and gap_info.get("unanswered_questions"):
        gaps = gap_info["unanswered_questions"][:3]
        lines.append("")
        lines.append("Areas that remain under-explored in the current literature:")
        for g in gaps:
            lines.append(f"  \u2022 {g['question']}")

    return "\n".join(lines)


def _synthesize_insights(key_sentences: list[dict], claim_insights: list[str],
                         entities: list[str], core_topic: str) -> list[dict]:
    """Generate human-readable insight cards from raw data.

    Each insight has a title and a 1-2 sentence explanation
    synthesized from the source material.
    """
    insights: list[dict] = []
    used_sentences: set[str] = set()

    # Strategy 1: Turn the best key sentences into insights
    for ks in key_sentences[:6]:
        sent = ks["sentence"]
        if len(sent) < 30 or sent[:30].lower() in used_sentences:
            continue
        used_sentences.add(sent[:30].lower())

        # Generate a title from the sentence (first noun phrase or key terms)
        title = _generate_insight_title(sent)
        if not title:
            continue

        # Clean the sentence for explanation
        explanation = sent
        if len(explanation) > 200:
            explanation = explanation[:200] + "..."

        src = ks["source"][:40]
        year_str = f" ({ks['year']})" if ks.get("year") else ""

        insights.append({
            "title": title,
            "explanation": f"{explanation} [{src}{year_str}]",
        })

    # Strategy 2: Turn claim insights into findings if we don't have enough
    if len(insights) < 3:
        for ci in claim_insights[:4]:
            if len(ci) > 15 and ci[:20].lower() not in used_sentences:
                used_sentences.add(ci[:20].lower())
                title = _generate_insight_title(ci)
                if title and title != ci:
                    insights.append({
                        "title": title,
                        "explanation": ci.capitalize() + ".",
                    })

    return insights[:5]


def _generate_insight_title(sentence: str) -> str:
    """Generate a short insight title from a sentence.

    Extracts the key concept or action as a readable title.
    """
    import re

    # Remove leading articles and common words
    s = sentence.strip()
    if not s:
        return ""

    # Try to find a meaningful phrase
    # Look for capitalized terms or key phrases
    words = s.split()[:8]
    if len(words) < 3:
        return ""

    # Take first few meaningful words as title
    title_words = []
    for w in words:
        clean = re.sub(r'[^\w\s-]', '', w).strip()
        if clean and len(clean) > 1:
            title_words.append(clean)
        if len(title_words) >= 5:
            break

    if len(title_words) < 2:
        return ""

    title = " ".join(title_words).capitalize()
    if len(title) > 60:
        title = title[:57] + "..."
    return title


def generate_summary(query: str, graph_summary: dict, top_docs: list[dict],
                     gap_info: dict | None = None) -> str:
    """Generate a research summary.

    Uses Ollama LLM if available, falls back to template.

    Args:
        query:         Original research query.
        graph_summary: Output from kg.get_consensus_summary().
        top_docs:      Documents used in analysis.
        gap_info:      Optional output from detect_gaps() for richer summaries.
    """
    if _ollama_available():
        try:
            prompt  = _build_prompt(query, graph_summary, top_docs, gap_info)
            summary = _call_ollama(prompt)
            logger.info("Generated LLM summary via Ollama (%s)", CFG.OLLAMA_MODEL)
            return summary
        except Exception as exc:
            logger.warning("Ollama call failed (%s), using template fallback.", exc)

    return _template_summary(query, graph_summary, top_docs, gap_info)