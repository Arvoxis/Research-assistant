"""
timeline.py
Research timeline — shows how understanding of a topic evolved over time.

Groups years into contextual eras with narrative descriptions of
what changed between periods, not just dates + raw triples.
"""

import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

ERA_MARKERS = {
    "FOUNDATIONAL": "◆",
    "EARLY":        "▶",
    "DEVELOPING":   "▶▶",
    "RECENT":       "▶▶▶",
    "LATEST":       "★",
    "CURRENT":      "●",
    "UNDATED":      "·",
}


def build_timeline(kg, top_docs: list[dict]) -> list[dict]:
    """Build a timeline from year-annotated graph edges.

    Args:
        kg:        KnowledgeGraph instance.
        top_docs:  List of documents (currently unused; kept for API compat).

    Returns:
        List of timeline entries, one per year (plus optional UNDATED).
    """
    year_to_claims: dict[int, list[dict]] = defaultdict(list)
    undated: list[dict] = []

    for u, v, data in kg.graph.edges(data=True):
        year  = data.get("year")
        claim = {
            "subject":  u,
            "relation": data["relation"],
            "object":   v,
            "weight":   data["weight"],
            "sources":  data.get("sources", []),
            "year":     year,
        }
        if year:
            year_to_claims[int(year)].append(claim)
        else:
            undated.append(claim)

    sorted_years = sorted(year_to_claims.keys())
    timeline: list[dict] = []
    for i, year in enumerate(sorted_years):
        claims = sorted(year_to_claims[year], key=lambda c: c["weight"], reverse=True)
        timeline.append({
            "year":      year,
            "era_label": _era_label(i, len(sorted_years)),
            "claims":    claims,
        })

    if undated:
        timeline.append({"year": None, "era_label": "UNDATED", "claims": undated})

    return timeline


def _era_label(index: int, total: int) -> str:
    """Assign an era label based on position in the sorted year list."""
    if total == 1:                return "CURRENT"
    if index == 0:                return "FOUNDATIONAL"
    if index == total - 1:        return "LATEST"
    ratio = index / (total - 1)
    if ratio <= 0.33:             return "EARLY"
    if ratio <= 0.66:             return "DEVELOPING"
    return "RECENT"


def _group_into_eras(timeline: list[dict]) -> list[dict]:
    """Group individual year entries into contiguous era ranges.

    Produces a list of era dicts, each covering a year range with
    aggregated claims and a narrative summary of the era's focus.
    """
    dated = [t for t in timeline if t["year"]]
    if not dated:
        return []

    # Group consecutive years sharing the same era label
    eras: list[dict] = []
    current_era = None
    for entry in dated:
        label = entry["era_label"]
        if current_era and current_era["label"] == label:
            current_era["years"].append(entry["year"])
            current_era["claims"].extend(entry["claims"])
            current_era["entries"].append(entry)
        else:
            if current_era:
                eras.append(current_era)
            current_era = {
                "label":  label,
                "years":  [entry["year"]],
                "claims": list(entry["claims"]),
                "entries": [entry],
            }
    if current_era:
        eras.append(current_era)

    # Build era summaries
    result: list[dict] = []
    for era in eras:
        years = era["years"]
        yr_range = (f"{min(years)}-{max(years)}"
                    if min(years) != max(years) else str(years[0]))

        # Sort claims by weight (most supported first)
        top_claims = sorted(era["claims"], key=lambda c: c["weight"], reverse=True)

        # Generate a narrative from the top claims
        narrative = _era_narrative(top_claims[:4])

        result.append({
            "label":     era["label"],
            "year_range": yr_range,
            "claim_count": len(era["claims"]),
            "narrative": narrative,
            "top_claims": top_claims[:3],
            "entries": era.get("entries", []),
        })

    return result


def _era_narrative(claims: list[dict]) -> str:
    """Generate a one-line narrative summary of what an era focused on."""
    if not claims:
        return "Limited data available for this period."

    # Use the top 2-3 claims to synthesize a narrative
    topics: list[str] = []
    for c in claims[:3]:
        subj = c["subject"]
        rel  = c["relation"]
        obj  = c["object"]
        # Build a readable phrase
        topics.append(f"{subj} {rel} {obj}")

    if len(topics) == 1:
        return f"Focus on: {topics[0]}"
    elif len(topics) == 2:
        return f"Research explored {topics[0]}, and {topics[1]}"
    else:
        return f"Research explored {topics[0]}, {topics[1]}, and {topics[2]}"


def render_timeline(timeline: list[dict]) -> None:
    """Print the research timeline with era narratives to stdout."""
    dated   = [t for t in timeline if t["year"]]
    undated = [t for t in timeline if not t["year"]]

    if not dated:
        print("  No temporal data — run --no-cache to refresh.\n")
        return

    years     = [t["year"] for t in dated]
    span      = f"{min(years)} → {max(years)}" if len(set(years)) > 1 else str(years[0])
    n_dated   = sum(len(t["claims"]) for t in dated)

    print(f"  Time span : {span}  ({n_dated} dated findings)")
    print()

    # Group into contextual eras
    eras = _group_into_eras(timeline)

    for i, era in enumerate(eras):
        marker = ERA_MARKERS.get(era["label"], "·")
        header = f"  {marker} {era['year_range']}  [{era['label']}]"
        print(header)
        print(f"  {'─' * 55}")

        # Narrative summary
        print(f"    {era['narrative']}")
        print()

        for entry in era.get("entries", []):
            year   = entry["year"]
            claims = entry["claims"]

            # Explicitly print the year boundary
            print(f"    [{year}]")

            # Show top supporting claims for this specific year
            for claim in claims[:3]:
                src = claim["sources"][0][:45] if claim["sources"] else ""
                w   = claim["weight"]
                line = f"      • {claim['subject']} → {claim['object']}"
                if w > 1:
                    line += f"  (×{w})"
                print(line)
                if src:
                    print(f"        ↳ {src}")
            print()

        # Transition arrow to next era
        if i < len(eras) - 1:
            print(f"             ↓")
        print()

    if undated:
        n = len(undated[0]["claims"])
        print(f"  · UNDATED  [{n} finding(s) from Wikipedia / web sources]")
        for c in undated[0]["claims"][:2]:
            print(f"      • {c['subject']} → {c['object']}")
        print()