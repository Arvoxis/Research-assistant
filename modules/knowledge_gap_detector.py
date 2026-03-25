"""
knowledge_gap_detector.py
Identifies what the retrieved literature does NOT answer.

Generates content-derived research questions based on what's actually
missing — no more generic template fill-in-the-blank questions.
"""

import logging
import re

import numpy as np

from modules.config       import CFG
from modules.shared_model import encode

logger = logging.getLogger(__name__)


def detect_gaps(query: str, kg, heatmap_zones: list[dict],
                claim_scores: dict) -> dict:
    """Detect knowledge gaps in the research output.

    Args:
        query:          Original research query.
        kg:             KnowledgeGraph instance.
        heatmap_zones:  Output from build_heatmap().
        claim_scores:   Output from score_all_claims().

    Returns:
        Dict with unanswered questions, sparse zones, dangling entities,
        coverage score, and total gap count.
    """
    core_topic = _extract_core_topic(query)
    edges      = list(kg.graph.edges(data=True))

    # Generate questions from actual content gaps
    unanswered = _content_derived_questions(
        core_topic, query, edges, heatmap_zones, kg
    )
    dangling   = _dangling_entities(kg)
    sparse     = [z["name"] for z in heatmap_zones if z["coverage"] < 0.08]

    n_total    = max(len(unanswered) + 5, 10)  # Dynamic total
    n_answered = n_total - len(unanswered)

    # Holistic coverage
    question_cov = n_answered / n_total if n_total else 1.0
    heatmap_avg  = (
        sum(z["coverage"] for z in heatmap_zones) / len(heatmap_zones)
        if heatmap_zones else 0.0
    )
    dangling_penalty = min(len(dangling) * 0.06, 0.30)
    sparse_penalty   = min(len(sparse)   * 0.05, 0.25)

    coverage = round(
        max(0.0, 0.45 * question_cov + 0.35 * heatmap_avg
            + 0.20 * 1.0 - dangling_penalty - sparse_penalty),
        3,
    )

    return {
        "core_topic":           core_topic,
        "unanswered_questions": unanswered,
        "dangling_entities":    dangling,
        "sparse_zones":         sparse,
        "coverage_score":       coverage,
        "total_gap_count":      len(unanswered) + len(sparse),
    }


def _content_derived_questions(core_topic: str, query: str,
                               edges: list, heatmap_zones: list[dict],
                               kg) -> list[dict]:
    """Generate research questions from actual content gaps.

    Three strategies:
    1. Heatmap zones with zero/low coverage → direct questions
    2. Entities with no explanation (sinks in the graph) → "What role does X play?"
    3. Adaptive fallback questions based on query type
    """
    questions: list[dict] = []
    seen: set[str] = set()

    # Strategy 1: Questions from uncovered heatmap zones
    for zone in heatmap_zones:
        if zone["coverage"] < 0.10 and zone["name"] not in seen:
            q = _zone_to_question(zone["name"], core_topic)
            if q:
                seen.add(zone["name"])
                questions.append({
                    "question": q,
                    "coverage": zone["coverage"],
                    "closest": zone.get("top_claim", "no claims in this area"),
                    "source": "heatmap_gap",
                })

    # Strategy 2: Questions from unexplained graph entities
    entities = list(kg.graph.nodes())
    for node in entities[:20]:
        if (kg.graph.in_degree(node) > 0
                and kg.graph.out_degree(node) == 0
                and len(node) > 8
                and node.lower() not in seen):
            words = node.strip().split()
            if len(words) >= 2 and len(words) <= 6:
                q = f"How does '{node}' relate to {core_topic}?"
                seen.add(node.lower())
                questions.append({
                    "question": q,
                    "coverage": 0.0,
                    "closest": f"Mentioned but not explained: {node}",
                    "source": "graph_sink",
                })
                if len(questions) >= 8:
                    break

    # Strategy 3: Adaptive fallback if we have too few questions
    if len(questions) < 3:
        fallback = _get_adaptive_fallback(query, core_topic)
        if edges:
            claim_texts = [f"{u} {d['relation']} {v}" for u, v, d in edges]
            q_embs = encode([f["question"] for f in fallback], normalize=True)
            c_embs = encode(claim_texts, normalize=True)
            sim_matrix = np.dot(q_embs, c_embs.T)

            for i, fb in enumerate(fallback):
                max_sim = float(np.max(sim_matrix[i]))
                if max_sim < CFG.COVERAGE_THRESHOLD and fb["question"] not in seen:
                    fb["coverage"] = round(max_sim, 3)
                    fb["closest"] = claim_texts[int(np.argmax(sim_matrix[i]))]
                    questions.append(fb)
                    seen.add(fb["question"])
        else:
            questions.extend(fallback)

    return questions[:8]


def _zone_to_question(zone_name: str, core_topic: str) -> str:
    """Convert a heatmap zone name into a research question."""
    zone_questions = {
        "definition": f"What exactly is {core_topic} and how is it formally defined?",
        "core mechanism": f"What is the step-by-step mechanism behind {core_topic}?",
        "assumption": f"What assumptions does {core_topic} rely on?",
        "limitation": f"What are the key limitations or failure modes of {core_topic}?",
        "use case": f"What are the most common real-world applications of {core_topic}?",
        "variant": f"What variants or alternatives to {core_topic} exist?",
        "historical": f"How has {core_topic} evolved over time?",
        "component": f"What are the key components or building blocks of {core_topic}?",
        "root cause": f"What are the underlying causes behind {core_topic}?",
        "contributing": f"What factors contribute to or influence {core_topic}?",
        "evidence": f"What empirical evidence supports current understanding of {core_topic}?",
        "consequence": f"What are the real-world consequences or impacts of {core_topic}?",
        "debate": f"What are the current debates or open questions about {core_topic}?",
        "prevention": f"What approaches exist to address or mitigate issues with {core_topic}?",
        "research": f"What are the latest research developments in {core_topic}?",
        "properties": f"What are the key properties and characteristics of {core_topic}?",
        "related": f"How does {core_topic} relate to similar concepts?",
    }

    name_lower = zone_name.lower()
    for key, question in zone_questions.items():
        if key in name_lower:
            return question
    return f"What does the research say about '{zone_name}' in the context of {core_topic}?"


def _get_adaptive_fallback(query: str, core_topic: str) -> list[dict]:
    """Generate a small set of adaptive fallback questions based on query type."""
    q = query.lower()

    if any(w in q for w in ["how", "work", "mechanism", "process"]):
        return [
            {"question": f"What are the mathematical foundations of {core_topic}?",
             "source": "adaptive"},
            {"question": f"How is {core_topic} different from related techniques?",
             "source": "adaptive"},
            {"question": f"What are common misconceptions about {core_topic}?",
             "source": "adaptive"},
        ]
    elif any(w in q for w in ["why", "cause", "reason"]):
        return [
            {"question": f"What evidence supports the primary causes of {core_topic}?",
             "source": "adaptive"},
            {"question": f"Are there competing theories about {core_topic}?",
             "source": "adaptive"},
            {"question": f"What preventive measures are known for {core_topic}?",
             "source": "adaptive"},
        ]
    else:
        return [
            {"question": f"What are the practical implications of {core_topic}?",
             "source": "adaptive"},
            {"question": f"How has understanding of {core_topic} changed recently?",
             "source": "adaptive"},
            {"question": f"What are the key open problems in {core_topic}?",
             "source": "adaptive"},
        ]


_LIKELY_TRUNCATED = re.compile(r"^[a-z]{1,4}$")
_ALLOWED_SHORT    = {"llm", "gpt", "rag", "nlp", "rnn", "cnn", "ai", "ml",
                     "dna", "rna", "atp", "o2", "co2", "uv", "ph"}


def _dangling_entities(kg) -> list[str]:
    """Find entities with incoming edges but no outgoing edges (sinks).

    Kept for debug section — not shown in main report.
    """
    dangling: list[str] = []
    for node in kg.graph.nodes():
        if (kg.graph.in_degree(node) > 0
                and kg.graph.out_degree(node) == 0
                and len(node) > 6):
            words = node.strip().split()
            if len(words) == 1:
                w = words[0].lower()
                if _LIKELY_TRUNCATED.match(w) and w not in _ALLOWED_SHORT:
                    continue
            if node.lower() in {"new study", "recent year", "warning",
                                 "most other country", "predetermine schedule"}:
                continue
            dangling.append(node)

    return sorted(dangling, key=lambda n: kg.graph.in_degree(n), reverse=True)[:5]


def _extract_core_topic(query: str) -> str:
    """Strip question words and articles to isolate the core topic.

    Handles compound phrases like 'why do llms hallucinate' →
    'LLMs hallucinate', 'what are the causes' → 'causes'.
    """
    cleaned = query.lower().strip()

    # Strip leading question phrases (order matters — longest first)
    QUESTION_PHRASES = [
        r"^tell me about\s+",
        r"^explain to me\s+",
        r"^can you explain\s+",
        r"^what (?:is|are|do|does|causes?|makes?)\s+",
        r"^why (?:do|does|is|are|would|should|can|could)\s+",
        r"^how (?:do|does|is|are|can|could|would|should)\s+",
        r"^when (?:do|does|is|are|did|will)\s+",
        r"^where (?:do|does|is|are|did|will)\s+",
        r"^who (?:is|are|does|did|will)\s+",
        r"^which\s+",
        r"^(how|what|why|when|where|who|explain|describe)\s+",
        r"^(do|does|is|are|can|could|should|would|will)\s+",
    ]

    for pattern in QUESTION_PHRASES:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # Strip articles and filler words
    cleaned = re.sub(
        r"\b(the|a|an|about|regarding|concerning|so|much|really)\b",
        "", cleaned,
    ).strip()

    # Collapse whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned.capitalize() if cleaned else query


def render_gaps(gaps: dict) -> None:
    """Print the gap analysis as a research roadmap to stdout."""
    core  = gaps["core_topic"]
    cov   = gaps["coverage_score"]
    total = gaps["total_gap_count"]

    filled = int(cov * 30)
    bar    = "█" * filled + "░" * (30 - filled)
    label  = (
        "Well-covered"      if cov >= 0.70 else
        "Partially covered" if cov >= 0.40 else
        "Significant gaps"
    )

    print(f'  Topic    : "{core}"')
    print(f"  Coverage : {cov:.0%}  {bar}  [{label}]")
    print()

    unanswered = gaps["unanswered_questions"]
    if unanswered:
        print(f"  Questions worth investigating:\n")
        for gap in unanswered:
            print(f"  ❓ {gap['question']}")
            if gap.get("closest") and "no claims" not in gap["closest"]:
                print(f"     Nearest finding: {gap['closest'][:72]}")
            print()
    else:
        print("  ✓ All major research questions appear to have coverage.\n")

    sparse = gaps["sparse_zones"]
    if sparse:
        print(f"  Under-researched areas:")
        for z in sparse:
            print(f"    • {z}")
        print()