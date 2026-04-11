# Research Intelligence Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-09A3D5?style=for-the-badge&logo=spacy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A multi-source research engine that retrieves, scores, clusters, and synthesises information — with real-time streaming results in your browser.**

</div>

---

## What It Does

Give it a research query. It fans out across arXiv, Wikipedia, and the web simultaneously, then runs a full NLP pipeline to surface what actually matters:

- **Semantic retrieval** — FAISS vector search ranks sources by relevance, not just keyword frequency
- **Claim extraction** — pulls discrete factual claims from each source
- **Evidence scoring** — weighs each claim by source quality and corroboration
- **Knowledge graph** — builds a NetworkX graph of entities and relationships from the results
- **Contradiction detection** — flags conflicting claims across sources
- **Topic clustering** — groups retrieved content into coherent themes
- **Timeline extraction** — orders events and developments chronologically
- **Knowledge gap detection** — identifies what your query didn't find answers for
- **Real-time streaming** — pipeline progress and results stream live to the browser via SSE

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web server | FastAPI + Uvicorn (SSE streaming) |
| NLP | spaCy (`en_core_web_sm`) |
| Semantic search | FAISS, sentence-transformers |
| Knowledge graph | NetworkX |
| Data sources | arXiv, Wikipedia, DuckDuckGo Search |
| Optional LLM | Ollama (local) — plug in Mistral or any model |
| Frontend | HTML, CSS, JavaScript |

---

## Getting Started

### Prerequisites
- Python 3.8+
- A webcam is **not** required — this is a text research tool

### Installation

```bash
git clone https://github.com/Arvoxis/Research-assistant.git
cd Research-assistant

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Run (Web UI)

```bash
python server.py
# Opens at http://localhost:8000
```

### Run (CLI)

```bash
python main.py
# Enter your query at the prompt
```

---

## Optional: LLM-Powered Summaries

The summariser can use a local LLM for higher-quality synthesis. No API key needed:

```bash
# Install Ollama from https://ollama.com, then:
ollama pull mistral
```

Without Ollama the engine still works — it falls back to extractive summarisation.

---

## Project Structure

```
Research-assistant/
├── main.py                  # CLI entry point (v9)
├── server.py                # FastAPI server with SSE streaming
├── requirements.txt
├── modules/
│   ├── config.py            # Centralised configuration
│   ├── pipeline.py          # Main orchestration
│   ├── retrieval.py         # Multi-source fetcher (arXiv, Wiki, DDG)
│   ├── embedding_store.py   # FAISS vector index
│   ├── claim_extraction.py  # NLP claim parsing
│   ├── evidence_scorer.py   # Source + claim quality scoring
│   ├── graph_builder.py     # NetworkX knowledge graph
│   ├── topic_clusterer.py   # Semantic topic grouping
│   ├── timeline.py          # Chronological event extraction
│   ├── knowledge_gap_detector.py
│   ├── summarizer.py        # Extractive + optional LLM summaries
│   ├── text_cleaner.py
│   └── shared_nlp.py        # Shared spaCy singleton
├── frontend/                # Browser UI (HTML/CSS/JS)
├── tests/
└── Docs/
```

---

## Running Tests

```bash
python -m pytest tests/
```

---

## Roadmap

- [ ] PDF and academic paper ingestion
- [ ] LLM follow-up question generation
- [ ] Export results to Markdown / PDF
- [ ] Source credibility scoring (domain authority, citation count)
- [ ] Browser extension integration

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Made by <a href="https://github.com/Arvoxis">Arvoxis</a>
</div>
