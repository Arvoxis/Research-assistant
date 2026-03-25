"""
topic_clusterer.py
Groups related knowledge graph edges into thematic clusters.
Uses agglomerative clustering on claim embeddings.
"""

import logging
import re
from collections import Counter

import numpy as np

from modules.shared_model import encode

logger = logging.getLogger(__name__)


def cluster_claims(kg, n_clusters: int | None = None) -> list[dict]:
    """Cluster all edges in the knowledge graph by semantic similarity.

    Args:
        kg:          KnowledgeGraph instance.
        n_clusters:  Number of clusters.  If None, auto-determined.

    Returns:
        List of cluster dicts sorted by size (largest first).
    """
    edges = list(kg.graph.edges(data=True))
    if len(edges) < 3:
        return []

    claim_texts = [
        f"{u} {data['relation']} {v}"
        for u, v, data in edges
    ]

    embeddings = encode(claim_texts, normalize=True)

    # Auto-determine cluster count: sqrt(n/2), between 2 and 6
    if n_clusters is None:
        n_clusters = max(2, min(6, int(np.sqrt(len(edges) / 2))))

    clusters = _greedy_cluster(embeddings, claim_texts, edges, n_clusters)

    # Label each cluster using its most central claim
    labeled: list[dict] = []
    for cluster in clusters:
        if not cluster["indices"]:
            continue

        centroid     = np.mean(
            [embeddings[i] for i in cluster["indices"]], axis=0,
        )
        centroid    /= np.linalg.norm(centroid) + 1e-9
        sims         = [
            float(np.dot(embeddings[i], centroid))
            for i in cluster["indices"]
        ]
        center_idx   = cluster["indices"][np.argmax(sims)]
        center_claim = claim_texts[center_idx]

        theme = _generate_theme_label(
            [claim_texts[i] for i in cluster["indices"]]
        )

        labeled.append({
            "theme":  theme,
            "size":   len(cluster["indices"]),
            "claims": [
                {
                    "text":     claim_texts[i],
                    "subject":  edges[i][0],
                    "relation": edges[i][2]["relation"],
                    "object":   edges[i][1],
                    "weight":   edges[i][2]["weight"],
                }
                for i in cluster["indices"]
            ],
            "central_claim": center_claim,
        })

    labeled.sort(key=lambda x: x["size"], reverse=True)
    logger.debug("Clustered %d edges into %d groups", len(edges), len(labeled))
    return labeled


def _greedy_cluster(
    embeddings: np.ndarray,
    texts: list[str],
    edges: list,
    n_clusters: int,
) -> list[dict]:
    """Greedy k-centre clustering without sklearn dependency."""
    n = len(embeddings)

    # Initialise: pick centroids by farthest-first traversal
    centroid_indices = [0]
    for _ in range(n_clusters - 1):
        min_dists = []
        for i in range(n):
            sims = [
                float(np.dot(embeddings[i], embeddings[c]))
                for c in centroid_indices
            ]
            min_dists.append(1.0 - max(sims))

        next_centroid = int(np.argmax(min_dists))
        if next_centroid not in centroid_indices:
            centroid_indices.append(next_centroid)

    # Assign each point to nearest centroid
    clusters = [{"centroid": c, "indices": []} for c in centroid_indices]

    for i in range(n):
        sims = [
            float(np.dot(embeddings[i], embeddings[c]))
            for c in centroid_indices
        ]
        nearest = int(np.argmax(sims))
        clusters[nearest]["indices"].append(i)

    return [c for c in clusters if c["indices"]]


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need",
    "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "but", "not", "this", "that", "these", "those",
    "it", "its", "they", "their", "we", "our", "you", "your",
    "use", "used", "using", "based", "also", "well", "such",
    "large", "language", "model", "llm",
}


def _generate_theme_label(claims: list[str]) -> str:
    """Generate a short readable theme label from a group of claims."""
    word_counts: Counter = Counter()
    for claim in claims:
        words = re.findall(r"[a-zA-Z]{4,}", claim.lower())
        for w in words:
            if w not in _STOPWORDS:
                word_counts[w] += 1

    if not word_counts:
        return "General Findings"

    top_words = [w for w, _ in word_counts.most_common(3)]
    label     = " & ".join(w.capitalize() for w in top_words[:2])
    return label if label else "General Findings"