"""
claim_extraction.py

Sentence-level semantic claim extraction.

Strategy:
  Stage 1 — Embed all sentences, keep only those relevant to the query
  Stage 2 — Run spaCy extraction ONLY on pre-confirmed relevant sentences
  Fallback — Use noun chunks directly if dependency parse fails

This guarantees every claim comes from a sentence already proven
to be about the topic.
"""

import logging
import re

import numpy as np

from modules.config     import CFG
from modules.shared_nlp import get_nlp

logger = logging.getLogger(__name__)

SKIP_SUBJECTS = {
    "i", "we", "you", "he", "she", "they", "it", "this", "that",
    "these", "those", "there", "here", "one", "all", "some", "any",
    "study", "paper", "research", "result", "analysis", "review",
    "article", "author", "document", "report", "figure", "table",
    "section", "chapter", "method", "approach", "work", "example",
    "case", "way", "fact", "thing", "number", "level", "type",
}

SKIP_VERBS = {
    "do", "make", "get", "give", "take", "come",
    "go", "say", "see", "know", "think", "want",
    "let", "mean",
}

_CLEAN_RE = re.compile(
    r'\[\d+\]|\(\d+\)|&[a-z]+;|={2,}|\[\[|\]\]|\{\{[^}]+\}\}'
)

# Dates that leak into claim subjects/objects
_DATE_RE = re.compile(
    r'\b(?:\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|'
    r'may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|'
    r'nov(?:ember)?|dec(?:ember)?)\s+\d{4})\b|'
    r'\b(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|'
    r'may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|'
    r'nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s*\d{4})\b|'
    r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|'
    r'\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b',
    re.IGNORECASE,
)


class ClaimExtractor:
    """Extract structured (subject, relation, object) claims from text."""

    def __init__(self) -> None:
        self.nlp        = get_nlp()
        self._query_emb = None
        self._query     = None

    def set_query(self, query: str, query_emb: np.ndarray) -> None:
        """Set the active query and its embedding for relevance scoring."""
        self._query     = query
        self._query_emb = query_emb

    def extract_claims(
        self,
        text: str,
        source_title: str = "",
        source_year: int | None = None,
        source_type: str = "web",
    ) -> list[dict]:
        """Extract claims from *text* that are relevant to the active query.

        Returns a list of claim dicts, each with subject, relation, object,
        sentence, relevance score, and source metadata.
        """
        if not text or len(text.strip()) < 50:
            return []
        if self._query_emb is None:
            raise RuntimeError("Call set_query() before extract_claims()")

        sentences = self._split_sentences(text)
        relevant  = self._select_relevant(sentences)
        if not relevant:
            return []

        claims: list[dict] = []
        seen: set[str] = set()
        for sent_text, sim_score in relevant:
            extracted = self._structure_claim(sent_text)
            if not extracted:
                continue
            subj, rel, obj = extracted
            key = f"{subj.lower()}|{rel}|{obj.lower()}"
            if key in seen:
                continue
            seen.add(key)
            claims.append({
                "subject":       subj,
                "relation":      rel,
                "object":        obj,
                "sentence":      sent_text,
                "relevance":     round(sim_score, 3),
                "_source_title": source_title,
                "_source_year":  source_year,
                "_source_type":  source_type,
            })
        logger.debug("Extracted %d claims from '%s'", len(claims), source_title[:40])
        return claims

    # ── Sentence splitting ────────────────────────────────────

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into clean sentences within word-count bounds."""
        doc = self.nlp(text[:8000])
        out: list[str] = []
        for sent in doc.sents:
            raw = _CLEAN_RE.sub(" ", sent.text.strip())
            raw = re.sub(r"\s+", " ", raw).strip()
            n_words = len(raw.split())
            if CFG.MIN_SENTENCE_WORDS <= n_words <= CFG.MAX_SENTENCE_WORDS:
                out.append(raw)
        return out

    # ── Relevance filtering ───────────────────────────────────

    def _select_relevant(self, sentences: list[str]) -> list[tuple[str, float]]:
        """Keep only sentences above the relevance threshold."""
        if not sentences:
            return []
        from modules.shared_model import encode

        embs = encode(sentences, normalize=True)
        sims = np.dot(embs, self._query_emb)
        scored = [
            (sentences[i], float(sims[i]))
            for i in range(len(sentences))
            if sims[i] >= CFG.SENTENCE_RELEVANCE_THRESHOLD
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:CFG.MAX_SENTENCES_PER_DOC]

    # ── Claim structuring ─────────────────────────────────────

    def _structure_claim(self, sentence: str) -> tuple[str, str, str] | None:
        """Parse sentence into (subject, relation, object) triple."""
        doc = self.nlp(sentence)

        # Strategy 1: proper dependency parse
        for token in doc:
            if token.dep_ != "ROOT":
                continue
            # Accept VERB and AUX (copular: "X is Y", "X are known to")
            if token.pos_ not in ("VERB", "AUX"):
                continue
            if token.lemma_.lower() in SKIP_VERBS:
                continue
            subj = self._get_subject(token)
            obj  = self._get_object(token)
            if subj and obj and subj.lower().split()[0] not in SKIP_SUBJECTS:
                return (self._clean(subj), token.lemma_.lower(), self._clean(obj))

        # Strategy 2: first + last meaningful noun chunks (allow common verbs)
        chunks = [
            ch for ch in doc.noun_chunks
            if ch.text.lower().split()[0] not in SKIP_SUBJECTS
            and len(ch.text.split()) >= 1
        ]
        if len(chunks) >= 2:
            subj = self._clean(chunks[0].text)
            obj  = self._clean(chunks[-1].text)
            between = [
                t for t in doc
                if chunks[0].end <= t.i < chunks[-1].start
                and t.pos_ == "VERB"
            ]
            # Accept any verb (including "is", "cause") for scientific text
            rel = between[0].lemma_.lower() if between else "relate to"
            if subj != obj and len(subj) > 2 and len(obj) > 2:
                return (subj, rel, obj)

        # Strategy 3: extract two most informative nouns + root verb
        # Catches dense academic sentences where chunks/deps fail
        informative = [
            t for t in doc
            if t.pos_ in ("NOUN", "PROPN")
            and t.text.lower() not in SKIP_SUBJECTS
            and len(t.text) > 2
        ]
        root_verb = next(
            (t for t in doc if t.dep_ == "ROOT" and t.pos_ == "VERB"),
            None,
        )
        if len(informative) >= 2:
            subj = self._clean(self._expand(informative[0]))
            obj  = self._clean(self._expand(informative[-1]))
            rel  = root_verb.lemma_.lower() if root_verb else "involve"
            if subj != obj and len(subj) > 2 and len(obj) > 2:
                return (subj, rel, obj)

        return None

    # ── Token expansion helpers ───────────────────────────────

    @staticmethod
    def _get_subject(verb) -> str | None:
        """Extract the noun-phrase subject of a verb token."""
        for ch in verb.children:
            if ch.dep_ in ("nsubj", "nsubjpass"):
                p = ClaimExtractor._expand(ch)
                if p and len(p.split()) <= 8:
                    return p
        return None

    @staticmethod
    def _get_object(verb) -> str | None:
        """Extract the noun-phrase object of a verb token."""
        for ch in verb.children:
            if ch.dep_ in ("dobj", "attr", "oprd"):
                p = ClaimExtractor._expand(ch)
                if p and len(p.split()) <= 8:
                    return p
        for ch in verb.children:
            if ch.dep_ == "prep":
                for gc in ch.children:
                    if gc.dep_ == "pobj":
                        p = ClaimExtractor._expand(gc)
                        if p and len(p.split()) <= 8:
                            return p
        return None

    @staticmethod
    def _expand(token) -> str:
        """Expand a token to its subtree, capped at 8 tokens."""
        subtree = sorted(token.subtree, key=lambda t: t.i)
        words: list[str] = []
        for t in subtree:
            if t.dep_ in ("relcl", "advcl", "ccomp") and t != token:
                break
            if not t.is_punct and not t.is_space:
                words.append(t.text)
            if len(words) >= 8:
                break
        return " ".join(words).strip()

    @staticmethod
    def _clean(text: str) -> str:
        """Strip determiners, dates, and extra whitespace."""
        text = _DATE_RE.sub("", text)  # remove leaked dates
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"^(the|a|an)\s+", "", text, flags=re.IGNORECASE)
        return text.strip()