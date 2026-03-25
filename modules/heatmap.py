"""
heatmap.py
Topic coverage heatmap — uses query-adaptive zones based on the type
of question asked, with cluster-derived zones as primary option.

Maps claims to research dimensions and scores coverage per zone.
"""

import logging
import re

import numpy as np

from modules.config       import CFG
from modules.shared_model import encode

logger = logging.getLogger(__name__)

# ── Query-adaptive zone sets ────────────────────────────────────
# Different question types need different research dimensions.

_ZONES_HOW_WORKS = [
    ("Definition & Overview",
     "definition what it is overview introduction concept meaning"),
    ("Core Mechanism",
     "mechanism process how it works function operation principle method step"),
    ("Key Assumptions",
     "assumption prerequisite condition requirement constraint assumes"),
    ("Limitations & Edge Cases",
     "limitation problem failure edge case when it breaks weakness drawback"),
    ("Practical Use Cases",
     "application use case example practice real world implementation deploy"),
    ("Variants & Alternatives",
     "variant alternative comparison other method different approach type"),
]

_ZONES_WHAT_IS = [
    ("Definition & Properties",
     "definition property characteristic feature attribute what it is meaning"),
    ("Historical Context",
     "history origin evolution development timeline when invented created"),
    ("Key Components",
     "component part element structure architecture building block"),
    ("Applications & Uses",
     "application use practice deploy real world industry production"),
    ("Limitations & Challenges",
     "limitation challenge problem risk weakness drawback constraint"),
    ("Related Concepts",
     "related similar connection comparison alternative other"),
]

_ZONES_WHY = [
    ("Root Causes",
     "cause root reason why happens origin source trigger mechanism"),
    ("Contributing Factors",
     "factor contribute influence affect lead condition variable"),
    ("Evidence & Studies",
     "evidence study research experiment data finding result demonstrate show"),
    ("Consequences & Impact",
     "consequence effect impact outcome result implication change"),
    ("Debates & Perspectives",
     "debate controversy perspective opinion disagree different view"),
    ("Prevention & Solutions",
     "prevent solution mitigation fix address resolve approach strategy"),
]

_ZONES_GENERIC = [
    ("How It Works (Mechanism)",
     "mechanism process how it works function operation principle"),
    ("Key Properties & Features",
     "property feature characteristic attribute component structure"),
    ("Applications & Use Cases",
     "application use practice treatment deploy real world production"),
    ("Limitations & Challenges",
     "limitation problem challenge failure weakness drawback risk"),
    ("Current Research & Trends",
     "research trend current recent new development advancement progress"),
    ("Open Questions & Debates",
     "debate controversy open question unknown uncertain future research"),
]

HEAT_SCALE = [
    (0.75, "████████████████████", "STRONG"),
    (0.50, "████████████░░░░░░░░", "GOOD"),
    (0.25, "▓▓▓▓▓░░░░░░░░░░░░░░░", "MODERATE"),
    (0.08, "▒▒░░░░░░░░░░░░░░░░░░", "SPARSE"),
    (0.00, "░░░░░░░░░░░░░░░░░░░░", "NOT FOUND"),
]


def _get_query_adaptive_zones(query: str) -> list[tuple[str, str]]:
    """Select heatmap zones based on the type of question being asked."""
    q = query.lower().strip()

    # "How does X work" / "How X works" / mechanism questions
    if re.search(r"\b(how|mechanism|process|works?|function|operat)\b", q):
        return _ZONES_HOW_WORKS

    # "What is X" / "What are X" / definition questions
    if re.search(r"^what\s+(is|are|does)\b", q) or re.search(r"\b(definition|meaning|concept)\b", q):
        return _ZONES_WHAT_IS

    # "Why does X" / "Why do X" / causal questions
    if re.search(r"^why\b", q) or re.search(r"\b(cause|reason|why)\b", q):
        return _ZONES_WHY

    return _ZONES_GENERIC


def _derive_zones_from_clusters(clusters: list[dict]) -> list[tuple[str, str]]:
    """Derive topic-specific zones from cluster analysis.

    Each cluster becomes a zone, using its theme as the name and
    its claim texts as the semantic seed.
    """
    if not clusters or len(clusters) < 2:
        return []

    zones: list[tuple[str, str]] = []
    for cl in clusters:
        theme = cl.get("theme", "General")
        # Use actual claim texts as the semantic seed for matching
        claim_texts = [c.get("text", "") for c in cl.get("claims", [])[:5]]
        seed = " ".join(claim_texts) if claim_texts else theme
        zones.append((theme, seed))

    return zones


def build_heatmap(kg, claim_scores: dict,
                  clusters: list[dict] | None = None,
                  query: str = "") -> list[dict]:
    """Build a coverage heatmap, preferring topic-specific zones.

    Args:
        kg:            KnowledgeGraph instance.
        claim_scores:  Score dicts from evidence_scorer.
        clusters:      Optional cluster output from topic_clusterer.
                       If provided, zones are derived from cluster themes.
        query:         Original query for adaptive zone selection.

    Returns:
        Sorted list of zone dicts (highest coverage first).
    """
    # Try cluster-derived zones first, then query-adaptive, then generic
    zones = _derive_zones_from_clusters(clusters) if clusters else []
    if len(zones) < 3:
        zones = _get_query_adaptive_zones(query) if query else _ZONES_GENERIC

    edges = list(kg.graph.edges(data=True))
    if not edges:
        return [{"name": n, "coverage": 0.0, "claim_count": 0,
                 "total_weight": 0, "top_claim": ""} for n, _ in zones]

    claim_texts = [f"{u} {d['relation']} {v}" for u, v, d in edges]
    zone_seeds  = [seed for _, seed in zones]

    claim_embs = encode(claim_texts, normalize=True)
    zone_embs  = encode(zone_seeds,  normalize=True)

    results: list[dict] = []
    for zi, (zone_name, _) in enumerate(zones):
        sims    = np.dot(claim_embs, zone_embs[zi])
        in_zone = [(i, float(sims[i])) for i in range(len(edges))
                   if sims[i] > CFG.ZONE_THRESHOLD]

        if not in_zone:
            results.append({"name": zone_name, "coverage": 0.0,
                             "claim_count": 0, "total_weight": 0, "top_claim": ""})
            continue

        total_weight   = sum(edges[i][2]["weight"] for i, _ in in_zone)
        quality_scores = [
            claim_scores.get((edges[i][0], edges[i][1]), {}).get("final", 0.3) * sim
            for i, sim in in_zone
        ]
        n        = len(in_zone)
        coverage = (
            0.40 * min(n / max(len(edges), 1) * 3, 1.0) +
            0.35 * min(total_weight / 5.0, 1.0)          +
            0.25 * float(np.mean(quality_scores))
        )

        best_i    = max(in_zone, key=lambda x: x[1])[0]
        top_claim = claim_texts[best_i]

        results.append({
            "name":         zone_name,
            "coverage":     round(float(coverage), 3),
            "claim_count":  n,
            "total_weight": total_weight,
            "top_claim":    top_claim,
        })

    return sorted(results, key=lambda z: z["coverage"], reverse=True)


def _heat(coverage: float) -> tuple[str, str]:
    """Return (bar, label) for a given coverage score."""
    for threshold, bar, label in HEAT_SCALE:
        if coverage >= threshold:
            return bar, label
    return HEAT_SCALE[-1][1], HEAT_SCALE[-1][2]


def render_heatmap(zones: list[dict]) -> None:
    """Print the heatmap table to stdout."""
    if not zones:
        print("  No heatmap data.\n")
        return

    print(f"  {'Research Area':<35} {'Coverage':<22} {'Claims':>6}  Level")
    print(f"  {'─'*35} {'─'*22} {'─'*6}  {'─'*10}")

    for zone in zones:
        bar, label = _heat(zone["coverage"])
        n          = zone["claim_count"]
        print(f"  {zone['name']:<35} {bar}  {n:>4} claim(s)  {label}")
        if zone.get("top_claim"):
            print(f"    ↳ {zone['top_claim'][:68]}")

    strong = [z for z in zones if z["coverage"] >= 0.50]
    sparse = [z for z in zones if z["coverage"] < 0.08]
    print()
    if strong:
        print(f"  ✓ Well-covered: {', '.join(z['name'] for z in strong)}")
    if sparse:
        print(f"  ✗ Thin coverage: {', '.join(z['name'] for z in sparse[:4])}")
    print()