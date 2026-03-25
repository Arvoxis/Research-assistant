"""
text_cleaner.py
Cleans raw document text: removes noise lines, web/wiki artefacts,
and recovers publication years where missing.
"""

import logging
import re

from modules.config import CFG

logger = logging.getLogger(__name__)

_NOISE_PATTERNS = [
    r"^(home|menu|search|login|sign in|sign up|subscribe|newsletter|"
    r"cookie|privacy policy|terms of service|all rights reserved)$",
    r"^(share|tweet|like|follow|comment|load more|advertisement|sponsored)$",
    r"^\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}$",
    r"^(updated|published|posted)\s*[:\-]?\s*\d",
    r"^by\s+[A-Z][a-z]+\s+[A-Z][a-z]+\s*$",
    r"^\d+\s*(min|minute|hour|day)s?\s*(read|ago)\s*$",
    r"^http[s]?://\S+$",
    r"^={2,}",                          # wiki section headers "== Heading =="
    r"^\*{2,}",                         # wiki bold markers
    r"^\[\[.*\]\]$",                    # wiki links
    r"^<.*>$",                          # HTML tags
]

_NOISE_RE = [re.compile(p, re.IGNORECASE) for p in _NOISE_PATTERNS]

_ARTIFACT_SUBS = [
    # Wiki markup artefacts
    (r"=\s*=+\s*[^=]*\s*=+\s*=",     " "),
    (r"\[\[([^\]|]+\|)?([^\]]+)\]\]", r"\2"),
    (r"\{\{[^}]+\}\}",                " "),
    (r"'{2,}",                        ""),
    # Web artefacts
    (r"([a-z]{2})([A-Z])",            r"\1 \2"),
    (r"([a-zA-Z])([,;:])([a-zA-Z])", r"\1\2 \3"),
    (r"&[a-z]+;",                     " "),
    (r"&#\d+;",                       " "),
    (r"\[\d+\]",                      ""),
    (r"\(\d+\)",                      ""),
    (r"[\.]{4,}",                     "..."),
    (r"[-_]{4,}",                     " "),
    (r"\s{2,}",                       " "),
]
_ARTIFACT_RE = [(re.compile(p, re.MULTILINE), r) for p, r in _ARTIFACT_SUBS]


def _is_noise_line(line: str) -> bool:
    """Return True if *line* is a navigation/boilerplate artefact."""
    line = line.strip()
    if not line:
        return True
    words = line.split()
    if len(words) < CFG.MIN_LINE_WORDS:
        return True
    if len(line) > CFG.MAX_LINE_CHARS:
        return True
    # Check symbol ratio
    alpha = sum(1 for c in line if c.isalpha())
    if alpha / len(line) < (1 - CFG.MAX_SYMBOL_RATIO):
        return True
    for pattern in _NOISE_RE:
        if pattern.match(line):
            return True
    return False


def _fix_artifacts(text: str) -> str:
    """Remove wiki/web formatting artefacts."""
    for pattern, replacement in _ARTIFACT_RE:
        text = pattern.sub(replacement, text)
    return text.strip()


def _extract_year_from_text(text: str) -> int | None:
    """Extract publication year from document body text (dynamic upper bound)."""
    upper = CFG.YEAR_UPPER_BOUND
    patterns = [
        r"(?:published|copyright|©|\(c\)|accepted|submitted|received)"
        r"[^\d]{0,15}(20\d{2}|19\d{2})",
        rf"\b(20(?:1[0-9]|2[0-{upper % 10}]))\b",
    ]
    for p in patterns:
        m = re.search(p, text[:3000], re.IGNORECASE)
        if m:
            year = int(m.group(1))
            if 2000 <= year <= upper:
                return year
    return None


def clean_document(text: str) -> str:
    """Clean a single document string."""
    if not text:
        return ""
    lines = re.split(r"\n+", text)
    clean_lines: list[str] = []
    for line in lines:
        line = line.strip()
        if _is_noise_line(line):
            continue
        line = _fix_artifacts(line)
        if len(line.split()) >= CFG.MIN_LINE_WORDS:
            clean_lines.append(line)
    cleaned = " ".join(clean_lines)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_all(docs: list[dict]) -> list[dict]:
    """Clean all documents and recover years from content where missing.

    Keeps ArXiv year metadata intact — never overwrites it.
    """
    cleaned: list[dict] = []
    for doc in docs:
        content = clean_document(doc.get("content", ""))
        if len(content.split()) < 15:
            continue

        updated = {**doc, "content": content}

        # Only try to recover year for docs that genuinely don't have one
        if not updated.get("year"):
            year = _extract_year_from_text(content)
            if year:
                updated["year"] = year

        cleaned.append(updated)

    logger.debug("Cleaned %d → %d documents", len(docs), len(cleaned))
    return cleaned