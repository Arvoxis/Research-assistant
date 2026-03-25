"""
graph_builder.py
Knowledge graph with:
  - Universal lemma normalisation
  - Shared model and NLP singletons
  - Embedding-based edge deduplication
  - Semantic contradiction detection (structured output)
"""

import logging

import networkx as nx
import numpy as np

from modules.config       import CFG
from modules.shared_model import encode
from modules.shared_nlp   import get_nlp

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """Directed knowledge graph of (subject, relation, object) claims."""

    def __init__(self) -> None:
        self.graph          = nx.DiGraph()
        self.nlp            = get_nlp()
        self.contradictions: list[dict] = []

    # ── Normalisation ─────────────────────────────────────────

    def _normalize(self, text: str) -> str:
        """Lemmatise and strip determiners / punctuation."""
        text = text.lower().strip()
        doc  = self.nlp(text)
        tokens = [
            t.lemma_ for t in doc
            if t.pos_ not in ("DET", "PUNCT", "SPACE") and not t.is_space
        ]
        result = " ".join(tokens).strip()
        return result if result else text

    # ── Building ──────────────────────────────────────────────

    def add_claim(self, subject: str, relation: str, obj: str,
                  source: str | None = None, year: int | None = None,
                  source_type: str | None = None) -> None:
        """Add a single claim edge to the graph."""
        subject  = self._normalize(subject)
        obj      = self._normalize(obj)
        relation = self._normalize(relation)

        if not subject or not obj or len(subject) < 2 or len(obj) < 2:
            return

        if self.graph.has_edge(subject, obj):
            edge = self.graph[subject][obj]
            edge["weight"] += 1
            if source and source not in edge["sources"]:
                edge["sources"].append(source)
            if source and source_type:
                edge["source_types"][source] = source_type
            if year and (edge.get("year") is None or year < edge["year"]):
                edge["year"] = year
        else:
            self.graph.add_node(subject, type="entity")
            self.graph.add_node(obj,     type="entity")
            st_map = {}
            if source and source_type:
                st_map[source] = source_type
            self.graph.add_edge(
                subject, obj,
                relation = relation,
                weight   = 1,
                sources  = [source] if source else [],
                source_types = st_map,
                year     = year,
            )

    def build_from_claims(self, claims: list[dict], source: str | None = None,
                          year: int | None = None,
                          source_type: str | None = None) -> None:
        """Add a batch of claim dicts to the graph."""
        for claim in claims:
            self.add_claim(
                claim["subject"],
                claim["relation"],
                claim["object"],
                source,
                year,
                source_type,
            )

    # ── Deduplication ─────────────────────────────────────────

    def merge_similar_edges(self, threshold: float | None = None) -> None:
        """Merge semantically similar edges using cosine similarity."""
        if threshold is None:
            threshold = CFG.MERGE_THRESHOLD

        edges = list(self.graph.edges(data=True))
        if len(edges) < 2:
            return

        texts      = [f"{u} {d['relation']} {v}" for u, v, d in edges]
        embeddings = encode(texts, normalize=True)
        merged: set[int] = set()

        for i in range(len(edges)):
            if i in merged:
                continue
            for j in range(i + 1, len(edges)):
                if j in merged:
                    continue

                sim = float(np.dot(embeddings[i], embeddings[j]))
                if sim >= threshold:
                    u1, v1, d1 = edges[i]
                    u2, v2, d2 = edges[j]

                    if not self.graph.has_edge(u1, v1) or not self.graph.has_edge(u2, v2):
                        continue

                    self.graph[u1][v1]["weight"] += d2["weight"]
                    for src in d2["sources"]:
                        if src and src not in self.graph[u1][v1]["sources"]:
                            self.graph[u1][v1]["sources"].append(src)

                    self.graph.remove_edge(u2, v2)
                    if self.graph.degree(u2) == 0:
                        self.graph.remove_node(u2)
                    if self.graph.degree(v2) == 0:
                        self.graph.remove_node(v2)
                    merged.add(j)

        logger.debug("Merged %d redundant edges", len(merged))

    # ── Contradiction detection ───────────────────────────────

    def detect_contradictions(self) -> list[dict]:
        """Detect edges with similar entities but opposing relations.

        Returns structured dicts with raw subject/object/relation fields —
        no pre-formatted display strings.
        """
        NEGATIVE = {
            "reduce", "decrease", "limit", "fail", "worsen", "prevent",
            "lack", "hinder", "harm", "damage", "impair", "weaken",
            "diminish", "oppose", "contradict", "negate", "undermine",
            "inhibit", "reject", "refute", "deny", "disagree",
        }
        POSITIVE = {
            "increase", "improve", "enhance", "boost", "enable", "support",
            "strengthen", "advance", "benefit", "help", "facilitate",
            "promote", "accelerate", "expand", "confirm", "validate",
            "verify", "prove", "establish",
        }

        edges = list(self.graph.edges(data=True))
        self.contradictions = []

        if len(edges) < 2:
            return []

        subjects  = [u for u, v, d in edges]
        objects   = [v for u, v, d in edges]
        subj_embs = encode(subjects, normalize=True)
        obj_embs  = encode(objects,  normalize=True)

        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                u1, v1, d1 = edges[i]
                u2, v2, d2 = edges[j]

                subj_sim = float(np.dot(subj_embs[i], subj_embs[j]))
                obj_sim  = float(np.dot(obj_embs[i],  obj_embs[j]))

                if subj_sim < 0.80 or obj_sim < 0.80:
                    continue

                r1 = d1["relation"].lower()
                r2 = d2["relation"].lower()

                r1_pos = any(w in r1 for w in POSITIVE)
                r1_neg = any(w in r1 for w in NEGATIVE)
                r2_pos = any(w in r2 for w in POSITIVE)
                r2_neg = any(w in r2 for w in NEGATIVE)

                if (r1_pos and r2_neg) or (r1_neg and r2_pos):
                    self.contradictions.append({
                        "subject_a":  u1,
                        "relation_a": r1,
                        "object_a":   v1,
                        "sources_a":  d1["sources"],
                        "subject_b":  u2,
                        "relation_b": r2,
                        "object_b":   v2,
                        "sources_b":  d2["sources"],
                        "confidence": round((subj_sim + obj_sim) / 2, 3),
                    })

        logger.debug("Detected %d contradictions", len(self.contradictions))
        return self.contradictions

    # ── Ranking ───────────────────────────────────────────────

    def rank_claims(self, top_n: int = 10) -> list[tuple]:
        """Rank edges by weight (most-supported first)."""
        edges = list(self.graph.edges(data=True))
        return sorted(edges, key=lambda x: x[2]["weight"], reverse=True)[:top_n]

    def rank_entities(self, top_n: int = 10) -> list[tuple]:
        """Rank nodes by degree centrality."""
        if self.graph.number_of_nodes() == 0:
            return []
        centrality = nx.degree_centrality(self.graph)
        filtered = {
            k: v for k, v in centrality.items()
            if len(k) > 3 and not k.isdigit()
        }
        return sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # ── Summary ───────────────────────────────────────────────

    def get_consensus_summary(self) -> dict:
        """Compute a full consensus summary for the report."""
        top_claims     = self.rank_claims(top_n=5)
        top_entities   = self.rank_entities(top_n=5)
        contradictions = self.detect_contradictions()

        return {
            "node_count":    self.graph.number_of_nodes(),
            "edge_count":    self.graph.number_of_edges(),
            "top_claims":    [
                {
                    "subject":  u,
                    "relation": d["relation"],
                    "object":   v,
                    "support":  d["weight"],
                    "sources":  d["sources"][:2],
                }
                for u, v, d in top_claims
            ],
            "key_entities":   [e for e, _ in top_entities],
            "contradictions": contradictions,
        }

    def summary(self) -> None:
        """Print a short graph stats summary."""
        print(f"  Nodes : {self.graph.number_of_nodes()}")
        print(f"  Edges : {self.graph.number_of_edges()}")