"""
retrieval.py
Multi-source document ingestion: ArXiv, Wikipedia, Web (DuckDuckGo).

Semantic Scholar disabled — re-enable once you have an API key.
  Get key at: https://www.semanticscholar.org/product/api
  Then set:   SS_API_KEY=your_key   and uncomment fetch_semantic_scholar()
"""

import logging
import time
from urllib.parse import urlparse

import arxiv     # type: ignore
import requests
import wikipedia  # type: ignore
from bs4 import BeautifulSoup

from modules.config import CFG

logger = logging.getLogger(__name__)

try:
    from ddgs import DDGS  # type: ignore
except ImportError:
    try:
        from duckduckgo_search import DDGS  # type: ignore
    except ImportError:
        DDGS = None


# ─────────────────────────────────────────────
# Content quality filtering
# ─────────────────────────────────────────────

BLOCKED_DOMAINS = {
    "genius.com", "azlyrics.com", "lyrics.com", "songlyrics.com",
    "musixmatch.com", "metrolyrics.com",
    "facebook.com", "twitter.com", "instagram.com", "tiktok.com",
    "reddit.com", "quora.com", "pinterest.com", "tumblr.com",
    "amazon.com", "ebay.com", "etsy.com", "walmart.com",
    "youtube.com", "spotify.com", "soundcloud.com",
    "imdb.com", "rottentomatoes.com",
}

WIKI_SKIP_KEYWORDS = {
    "discography", "filmography", "album", "single", "song",
    "episode", "season", "band", "musician", "actor", "actress",
    "footballer", "sportsperson", "reality", "television series",
    "video game", "fictional",
}

RESEARCH_SIGNALS = {
    "research", "study", "analysis", "evidence", "effect", "impact",
    "theory", "mechanism", "process", "system", "method", "result",
    "finding", "data", "experiment", "clinical", "review", "journal",
    "published", "scientist", "discovered", "shows", "suggests",
    "according", "based on", "demonstrate", "conclude", "found that",
    "associated with", "compared", "significant", "increase", "decrease",
}


def _is_research_content(title: str, content: str) -> bool:
    """Return True if title+content look like research (not entertainment)."""
    title_lower   = title.lower()
    content_lower = content.lower()[:500]

    entertainment_signals = {
        "lyrics", "song", "album", "tracklist", "chord", "tab",
        "buy", "shop", "price", "review of", "watch online",
        "download", "stream", "episode", "season",
    }
    for signal in entertainment_signals:
        if signal in title_lower:
            return False

    signal_count = sum(1 for s in RESEARCH_SIGNALS if s in content_lower)
    return signal_count >= 2


def _is_blocked_url(url: str) -> bool:
    """Check whether *url* belongs to a blocked domain (proper URL parsing)."""
    try:
        netloc = urlparse(url).netloc.lower().removeprefix("www.")
        return netloc in BLOCKED_DOMAINS
    except Exception:
        return False


# ─────────────────────────────────────────────
# ArXiv
# ─────────────────────────────────────────────

import re as _re


def _simplify_for_arxiv(query: str) -> str:
    """Strip question words and keep only content terms for ArXiv search."""
    q = _re.sub(
        r"^(how|what|why|when|where|who|which|do|does|is|are|can|could|"
        r"should|would|will|explain|describe|tell me about)\s+",
        "", query.lower().strip(), flags=_re.IGNORECASE,
    )
    q = _re.sub(r"\b(the|a|an|to|of|in|for|and|or|but)\b", " ", q)
    return _re.sub(r"\s+", " ", q).strip()


_STOP_WORDS = {
    "the", "a", "an", "to", "of", "in", "for", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "how", "what", "why", "when", "where", "who", "which",
    "can", "could", "should", "would", "will", "may", "might",
    "this", "that", "these", "those", "it", "its",
    "with", "from", "about", "on", "at", "by", "as",
    "not", "no", "so", "very", "really", "work", "works",
}


def _extract_core_keywords(query: str) -> set[str]:
    """Extract meaningful keywords from query for relevance checking."""
    words = set(_re.findall(r'\b\w{2,}\b', query.lower()))
    return words - _STOP_WORDS


def fetch_arxiv(query: str, max_results: int = 15) -> list[dict]:
    """Fetch papers from ArXiv using the Client API.

    Uses a 30s timeout to handle slow connections.
    Tries the original query first; if 0 results, retries with simplified terms.
    """
    try:
        client = arxiv.Client(
            page_size=max_results,
            delay_seconds=1.0,
            num_retries=2,
        )
        papers = _arxiv_search(client, query, max_results)

        # Retry with simplified query if we got nothing
        if not papers:
            simplified = _simplify_for_arxiv(query)
            if simplified and simplified != query.lower().strip():
                logger.info("[ArXiv] Retrying with simplified query: '%s'", simplified)
                papers = _arxiv_search(client, simplified, max_results)

        return papers
    except Exception as exc:
        logger.warning("[ArXiv] Error/timeout: %s", exc)
        return []


def _arxiv_search(client, query: str, max_results: int) -> list[dict]:
    """Execute a single ArXiv search and return paper dicts.

    Filters out papers whose title+abstract don't contain any
    core keyword from the query — prevents off-topic results.
    """
    core_kw = _extract_core_keywords(query)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers: list[dict] = []
    for result in client.results(search):
        # Relevance check: title+abstract must contain at least 1 core keyword
        combined = (result.title + " " + result.summary).lower()
        if core_kw and not any(kw in combined for kw in core_kw):
            logger.debug("[ArXiv] Rejected off-topic: %s", result.title[:60])
            continue
        papers.append({
            "title":   result.title,
            "content": result.summary[:CFG.CONTENT_TRUNCATE_ARXIV],
            "source":  "arxiv",
            "url":     result.entry_id,
            "year":    result.published.year,
        })
    return papers


def fetch_academic_fallback(query: str, max_results: int = 8) -> list[dict]:
    """Fallback: fetch academic papers via DuckDuckGo when ArXiv times out.

    Searches for 'site:arxiv.org' and research PDFs to find academic content
    without relying on the ArXiv API.
    """
    if DDGS is None:
        return []

    docs: list[dict] = []
    academic_query = f"{query} site:arxiv.org OR research paper study"

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(
                academic_query,
                max_results=max_results + 3,
                safesearch="off",
            ))

        for r in results:
            if len(docs) >= max_results:
                break

            url     = r.get("href") or r.get("url", "")
            title   = r.get("title", "").strip()
            snippet = r.get("body", "").strip()

            if not snippet or len(snippet) < 80:
                continue

            # Classify as arxiv if URL contains arxiv.org
            source = "arxiv" if "arxiv.org" in url.lower() else "web"

            # Try scraping for more content
            full_content = _scrape_article(url) if url and "arxiv.org" not in url else ""
            content = full_content if len(full_content) > len(snippet) else snippet

            if len(content) < 100:
                continue

            docs.append({
                "title":   title,
                "content": content[:CFG.CONTENT_TRUNCATE_ARXIV],
                "source":  source,
                "url":     url,
                "year":    None,
            })

    except Exception as exc:
        logger.warning("[Academic fallback] Error: %s", exc)

    return docs


# ─────────────────────────────────────────────
# Wikipedia
# ─────────────────────────────────────────────

def fetch_wikipedia(query: str, max_results: int = 4) -> list[dict]:
    """Fetch articles from Wikipedia."""
    docs: list[dict] = []
    query_words = set(query.lower().split()) - {
        "what", "why", "how", "when", "where", "who", "which",
        "do", "does", "is", "are", "the", "a", "an", "of", "in",
        "to", "for", "and", "or", "on", "with", "at", "by", "from",
    }

    def _title_relevant(title: str) -> bool:
        """Check if Wikipedia title has meaningful overlap with query."""
        title_words = set(title.lower().split()) - {
            "the", "a", "an", "of", "in", "to", "for", "and", "or",
        }
        if not query_words or not title_words:
            return True
        # At least one query content word must appear in title or title word in query
        overlap = query_words & title_words
        if overlap:
            return True
        # Check partial matches — require ≥4 chars and >60% of shorter word
        for qw in query_words:
            for tw in title_words:
                if len(qw) < 4 or len(tw) < 4:
                    continue
                shorter = min(len(qw), len(tw))
                if qw in tw or tw in qw:
                    match_len = min(len(qw), len(tw))
                    if match_len / shorter >= 0.6:
                        return True
        return False

    try:
        search_results = wikipedia.search(query, results=max_results + 3)

        for title in search_results:
            if len(docs) >= max_results:
                break
            if any(kw in title.lower() for kw in WIKI_SKIP_KEYWORDS):
                continue

            try:
                page    = wikipedia.page(title, auto_suggest=False)
                content = page.content[:CFG.CONTENT_TRUNCATE_WEB]

                if not _is_research_content(page.title, content):
                    continue
                if not _title_relevant(page.title):
                    logger.debug("[Wikipedia] Skipping off-topic: %s", page.title)
                    continue

                docs.append({
                    "title":   page.title,
                    "content": content,
                    "source":  "wikipedia",
                    "url":     page.url,
                    "year":    None,
                })
                time.sleep(0.3)

            except wikipedia.exceptions.DisambiguationError as exc:
                try:
                    page    = wikipedia.page(exc.options[0], auto_suggest=False)
                    content = page.content[:CFG.CONTENT_TRUNCATE_WEB]
                    if _is_research_content(page.title, content) and _title_relevant(page.title):
                        docs.append({
                            "title":   page.title,
                            "content": content,
                            "source":  "wikipedia",
                            "url":     page.url,
                            "year":    None,
                        })
                except Exception:
                    pass
            except Exception:
                continue

    except Exception as exc:
        logger.warning("[Wikipedia] Error: %s", exc)

    return docs





# ─────────────────────────────────────────────
# Web Search (DuckDuckGo)
# ─────────────────────────────────────────────

def fetch_web(query: str, max_results: int = 10) -> list[dict]:
    """Fetch web articles via DuckDuckGo search."""
    if DDGS is None:
        logger.warning("[Web] ddgs not installed. Run: pip install ddgs")
        return []

    docs: list[dict] = []
    research_query = f"{query} research explanation"

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(
                research_query,
                max_results=max_results + 5,
                safesearch="off",
            ))

        for r in results:
            if len(docs) >= max_results:
                break

            url     = r.get("href") or r.get("url", "")
            title   = r.get("title", "").strip()
            snippet = r.get("body", "").strip()

            if url and _is_blocked_url(url):
                continue
            if not snippet or len(snippet) < 80:
                continue
            if not _is_research_content(title, snippet):
                continue

            full_content = _scrape_article(url) if url else ""
            content      = full_content if len(full_content) > len(snippet) else snippet

            if len(content) < CFG.MIN_CONTENT_LENGTH:
                continue

            docs.append({
                "title":   title,
                "content": content[:CFG.CONTENT_TRUNCATE_WEB],
                "source":  "web",
                "url":     url,
                "year":    None,
            })

    except Exception as exc:
        logger.warning("[Web] Error: %s", exc)

    return docs


def _scrape_article(url: str) -> str:
    """Best-effort article scrape — returns plain text or empty string."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=CFG.SCRAPE_TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text(strip=True) for p in paragraphs)
        return text[:CFG.CONTENT_TRUNCATE_WEB]
    except Exception:
        return ""


# ─────────────────────────────────────────────
# Master ingestion function
# ─────────────────────────────────────────────

def fetch_all_sources(query: str, skip_arxiv: bool = False) -> list[dict]:
    """Fetch and deduplicate documents from all available sources.

    Args:
        query:       Search query string.
        skip_arxiv:  If True, skip ArXiv (caller handles it separately).
    """
    arxiv_docs: list[dict] = []
    if not skip_arxiv:
        print("  → Fetching from ArXiv...")
        arxiv_docs = fetch_arxiv(query, max_results=15)
        print(f"     {len(arxiv_docs)} papers found")

    print("  → Fetching from Wikipedia...")
    wiki_docs = fetch_wikipedia(query, max_results=5)
    print(f"     {len(wiki_docs)} articles found")

    print("  → Fetching from Web (DuckDuckGo)...")
    web_docs = fetch_web(query, max_results=10)
    print(f"     {len(web_docs)} articles found")

    all_docs = arxiv_docs + wiki_docs + web_docs

    if not all_docs:
        return []

    # Deduplicate by title
    seen_titles: set[str] = set()
    unique_docs: list[dict] = []
    for doc in all_docs:
        title_key = doc["title"].lower().strip()
        if title_key not in seen_titles and len(doc["content"].strip()) >= CFG.MIN_CONTENT_LENGTH:
            seen_titles.add(title_key)
            unique_docs.append(doc)

    print(f"\n  Total unique documents collected: {len(unique_docs)}")
    return unique_docs