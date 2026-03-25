/* ═══════════════════════════════════════════════════════════════
   Antigravity — Frontend Application v2
   Richer outputs, clickable source links, better claim context
   ═══════════════════════════════════════════════════════════════ */

(function () {
  'use strict';

  // ── DOM References ───────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const landing = $('#landing');
  const results = $('#results');
  const searchInput = $('#search-input');
  const searchBtn = $('#search-btn');
  const noCacheToggle = $('#no-cache-toggle');
  const progressContainer = $('#progress-container');
  const progressFill = $('#progress-fill');
  const progressLabel = $('#progress-label');
  const progressPct = $('#progress-pct');
  const progressStages = $('#progress-stages');
  const reportContainer = $('#report-container');
  const reportHeader = $('#report-header');
  const historyPanel = $('#history-panel');
  const historyList = $('#history-list');
  const logoGroup = $('#logo-group');

  // ── State ────────────────────────────────────────────────
  let isSearching = false;
  let currentEventSource = null;

  // ── Stage map for progress stages ────────────────────────
  const STAGE_ORDER = ['model', 'fetch', 'clean', 'embed', 'search', 'claims', 'graph', 'report'];
  const STAGE_MAP = {
    'init': 'model', 'model': 'model',
    'cache': 'fetch',
    'fetch': 'fetch',
    'clean': 'clean',
    'embed': 'embed',
    'search': 'search',
    'claims': 'claims',
    'graph': 'graph',
    'report': 'report',
    'complete': 'report',
  };

  // Source credibility stars
  const SOURCE_STARS = {
    arxiv: '★★★★★',
    semantic_scholar: '★★★★☆',
    wikipedia: '★★★☆☆',
    web: '★★☆☆☆',
  };

  // ── Initialize ───────────────────────────────────────────
  function init() {
    searchBtn.addEventListener('click', startSearch);
    searchInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') startSearch();
    });

    $$('.suggestion').forEach((btn) => {
      btn.addEventListener('click', () => {
        searchInput.value = btn.dataset.query;
        startSearch();
      });
    });

    logoGroup.addEventListener('click', showLanding);
    $('#btn-new').addEventListener('click', showLanding);
    $('#btn-history').addEventListener('click', toggleHistory);
    $('#close-history').addEventListener('click', toggleHistory);

    document.addEventListener('click', (e) => {
      const header = e.target.closest('.section-header');
      if (!header) return;
      const targetId = header.dataset.target;
      const body = document.getElementById(targetId);
      if (body) {
        body.classList.toggle('collapsed');
        header.classList.toggle('collapsed');
      }
    });

    window.addEventListener('scroll', () => {
      const header = $('#app-header');
      header.classList.toggle('scrolled', window.scrollY > 20);
    });

    renderHistory();
    setTimeout(() => searchInput.focus(), 300);
  }

  // ── Navigation ───────────────────────────────────────────
  function showLanding() {
    if (currentEventSource) {
      currentEventSource.close();
      currentEventSource = null;
    }
    isSearching = false;
    landing.classList.add('active');
    results.classList.remove('active');
    searchInput.value = '';
    searchInput.focus();
  }

  function showResults() {
    landing.classList.remove('active');
    results.classList.add('active');
    progressContainer.style.display = 'block';
    reportContainer.classList.add('hidden');
    resetProgress();
  }

  // ── Search ───────────────────────────────────────────────
  function startSearch() {
    const query = searchInput.value.trim();
    if (!query || isSearching) return;

    isSearching = true;
    searchBtn.disabled = true;
    showResults();
    saveToHistory(query);

    const noCache = noCacheToggle.checked;
    const url = `/api/search?q=${encodeURIComponent(query)}&no_cache=${noCache}`;

    currentEventSource = new EventSource(url);

    currentEventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        handleEvent(data);
      } catch (err) {
        console.error('Parse error:', err);
      }
    };

    currentEventSource.onerror = () => {
      currentEventSource.close();
      currentEventSource = null;
      isSearching = false;
      searchBtn.disabled = false;
      progressLabel.textContent = 'Connection lost. Please try again.';
    };
  }

  // ── Event Handler ────────────────────────────────────────
  function handleEvent(evt) {
    const pct = Math.round(evt.progress * 100);
    progressFill.style.width = pct + '%';
    progressLabel.textContent = evt.message;
    progressPct.textContent = pct + '%';

    const currentStage = STAGE_MAP[evt.stage] || evt.stage;
    const currentIndex = STAGE_ORDER.indexOf(currentStage);

    $$('.stage').forEach((el, i) => {
      el.classList.remove('active', 'done');
      if (i < currentIndex) el.classList.add('done');
      else if (i === currentIndex) el.classList.add('active');
    });

    if (evt.stage === 'complete' && evt.data) {
      currentEventSource.close();
      currentEventSource = null;
      isSearching = false;
      searchBtn.disabled = false;

      $$('.stage').forEach((el) => {
        el.classList.remove('active');
        el.classList.add('done');
      });

      setTimeout(() => {
        progressContainer.style.display = 'none';
        renderReport(evt.data);
      }, 600);
    }

    if (evt.stage === 'error') {
      currentEventSource.close();
      currentEventSource = null;
      isSearching = false;
      searchBtn.disabled = false;
      progressLabel.textContent = '❌ ' + evt.message;
    }
  }

  // ── Progress Reset ───────────────────────────────────────
  function resetProgress() {
    progressFill.style.width = '0%';
    progressLabel.textContent = 'Initializing...';
    progressPct.textContent = '0%';
    $$('.stage').forEach((el, i) => {
      el.classList.remove('active', 'done');
      if (i === 0) el.classList.add('active');
    });
  }

  // ── Report Rendering ─────────────────────────────────────
  function renderReport(data) {
    reportContainer.classList.remove('hidden');

    // Header with stats
    const docCount = data.doc_count || data.sources?.length || 0;
    const claimCount = data.claim_count || data.scored_claims?.length || 0;
    reportHeader.innerHTML = `
            <h2>Research Report</h2>
            <div class="query-text">${esc(data.query)}</div>
            <div style="display:flex;gap:20px;justify-content:center;margin-top:16px;font-size:0.82rem;color:var(--text-muted)">
                <span>📚 ${docCount} sources analyzed</span>
                <span>⚡ ${claimCount} claims extracted</span>
                <span>🕸️ ${data.graph_stats?.nodes || 0} concepts mapped</span>
            </div>
        `;

    const sections = [
      { fn: renderSummary, delay: 0 },
      { fn: renderEvidence, delay: 50 },
      { fn: renderSources, delay: 100 },
      { fn: renderTimeline, delay: 150 },
      { fn: renderHeatmap, delay: 200 },
      { fn: renderContradictions, delay: 250 },
      { fn: renderGaps, delay: 300 },
      { fn: renderRecommendedReads, delay: 350 },
      { fn: renderGraph, delay: 400 },
      { fn: renderClaims, delay: 450 },
      { fn: renderConcepts, delay: 500 },
      { fn: renderClusters, delay: 550 },
      { fn: renderEval, delay: 600 },
    ];

    sections.forEach(({ fn, delay }) => {
      setTimeout(() => fn(data), delay);
    });

    setTimeout(() => {
      reportHeader.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
  }

  // ═══════════════════════════════════════════════════════════
  //  SECTION RENDERERS — Richer, more useful output
  // ═══════════════════════════════════════════════════════════

  // ── Summary ──────────────────────────────────────────────
  function renderSummary(data) {
    const body = $('#summary-body');
    const text = data.summary || 'No summary available.';

    // Parse summary — split into paragraphs and insight cards
    const rawLines = text.split('\n');
    let html = '<div class="summary-text">';
    let inInsight = false;

    rawLines.forEach(line => {
      const trimmed = line.trim();
      if (!trimmed) {
        if (inInsight) { html += '</div>'; inInsight = false; }
        return;
      }

      // Insight card (starts with 📌)
      if (trimmed.startsWith('\uD83D\uDCCC') || trimmed.startsWith('📌')) {
        if (inInsight) html += '</div>';
        const title = trimmed.replace(/^📌\s*/, '').replace(/^\uD83D\uDCCC\s*/, '');
        html += `<div class="summary-insight-card"><div class="insight-title">📌 ${esc(title)}</div>`;
        inInsight = true;
      } else if (inInsight && (trimmed.startsWith('   ') || trimmed.startsWith('\t'))) {
        // Insight explanation (indented)
        html += `<div class="insight-explanation">${esc(trimmed.trim())}</div>`;
      } else {
        if (inInsight) { html += '</div>'; inInsight = false; }
        html += `<p style="margin-bottom:12px">${esc(trimmed)}</p>`;
      }
    });
    if (inInsight) html += '</div>';
    html += '</div>';

    // Quick insights from data
    const insights = [];
    if (data.graph_stats?.multi_source > 0) {
      insights.push(`<span class="insight-chip cyan">🔗 ${data.graph_stats.multi_source} claims verified across multiple sources</span>`);
    }
    if (data.contradictions?.length > 0) {
      insights.push(`<span class="insight-chip rose">⚔️ ${data.contradictions.length} contradictions found across sources</span>`);
    }
    const cov = data.gaps?.coverage_score || 0;
    if (cov > 0) {
      const label = cov >= 0.7 ? 'Well-covered topic' : cov >= 0.4 ? 'Partially covered' : 'Significant knowledge gaps';
      insights.push(`<span class="insight-chip ${cov >= 0.7 ? 'emerald' : cov >= 0.4 ? 'amber' : 'rose'}">📊 ${label} (${Math.round(cov * 100)}% coverage)</span>`);
    }

    if (insights.length) {
      html += `<div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:16px;padding-top:14px;border-top:1px solid var(--glass-border)">${insights.join('')}</div>`;
    }

    body.innerHTML = html;
  }

  // ── Evidence Cards — real sentences from sources ──────────
  function renderEvidence(data) {
    const body = $('#evidence-body');
    const cards = data.evidence_cards || [];

    if (!cards.length) {
      // Fallback: use scored_claims with sentences
      const claims = (data.scored_claims || []).filter(c => c.sentence);
      if (!claims.length) {
        body.innerHTML = noDataHtml('No evidence sentences available');
        return;
      }

      let html = `<p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Key findings extracted directly from source documents.</p>`;
      claims.slice(0, 8).forEach((c, i) => {
        const confClass = c.score >= 0.6 ? 'emerald' : c.score >= 0.35 ? 'cyan' : 'amber';
        const confLabel = c.score >= 0.6 ? 'High confidence' : c.score >= 0.35 ? 'Moderate' : 'Low';
        const icon = c.score >= 0.6 ? '🟢' : '🟡';
        const src = c.sources?.[0] || 'Unknown source';
        html += `
          <div class="evidence-card" style="animation-delay:${i * 60}ms">
            <div class="evidence-sentence">${icon} "${esc(c.sentence)}"</div>
            <div class="evidence-meta">
              <span class="evidence-source">${esc(truncate(src, 55))}</span>
              <span class="insight-chip ${confClass}" style="font-size:0.68rem;padding:2px 8px">${confLabel}</span>
            </div>
          </div>`;
      });
      body.innerHTML = html;
      return;
    }

    let html = `<p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Key findings extracted directly from source documents, ranked by relevance and evidence quality.</p>`;

    cards.forEach((card, i) => {
      const confClass = card.confidence === 'High' ? 'emerald' : 'amber';
      const icon = card.confidence === 'High' ? '🟢' : '🟡';
      const yearStr = card.year ? ` (${card.year})` : '';
      const relevStr = card.relevance !== undefined ? `<span style="font-size:0.72rem;color:var(--text-muted);margin-left:auto">Relevance: ${(card.relevance * 100).toFixed(0)}%</span>` : '';

      const sourceLink = card.url
        ? `<a href="${esc(card.url)}" target="_blank" rel="noopener" class="claim-source-link">${esc(truncate(card.source, 55))}</a>`
        : `<span>${esc(truncate(card.source, 55))}</span>`;

      html += `
        <div class="evidence-card" style="animation-delay:${i * 60}ms">
          <div class="evidence-sentence">${icon} "${esc(card.sentence)}"</div>
          <div class="evidence-meta">
            <span class="evidence-source">${sourceLink}${yearStr}</span>
            <span class="insight-chip ${confClass}" style="font-size:0.68rem;padding:2px 8px">${card.confidence} confidence</span>
            ${relevStr}
          </div>
        </div>`;
    });

    body.innerHTML = html;
  }

  // ── Sources — with clickable links ───────────────────────
  function renderSources(data) {
    const body = $('#sources-body');
    const LABELS = {
      arxiv: 'ArXiv Papers', semantic_scholar: 'Semantic Scholar',
      wikipedia: 'Wikipedia', web: 'Web Articles',
    };

    // Source count badges
    let countsHtml = '<div class="source-counts">';
    for (const [src, count] of Object.entries(data.source_counts || {})) {
      const stars = SOURCE_STARS[src] || '★★☆☆☆';
      countsHtml += `
                <div class="source-badge ${src}">
                    <strong>${count}</strong> ${LABELS[src] || src}
                    <span style="font-size:0.72rem;opacity:0.7;margin-left:4px">${stars}</span>
                </div>`;
    }
    countsHtml += '</div>';

    // Source list with links
    let listHtml = '<ul class="source-list">';
    (data.sources || []).forEach((s) => {
      const yearStr = s.year ? `<span class="source-year">(${s.year})</span>` : '';
      const stars = SOURCE_STARS[s.source] || '★★☆☆☆';
      const titleContent = s.url
        ? `<a href="${esc(s.url)}" target="_blank" rel="noopener" class="source-link">${esc(s.title)}</a>`
        : `<span class="source-title">${esc(s.title)}</span>`;

      listHtml += `
                <li class="source-item">
                    <span class="source-num">${s.index}.</span>
                    <span class="source-tag ${s.source}">${s.source}</span>
                    <div style="flex:1;min-width:0">
                        <div>${titleContent} ${yearStr}</div>
                        ${s.url ? `<div class="source-url">${esc(s.url)}</div>` : ''}
                    </div>
                    <span style="font-size:0.72rem;color:var(--text-muted);flex-shrink:0">${stars}</span>
                </li>`;
    });
    listHtml += '</ul>';

    body.innerHTML = countsHtml + listHtml;
  }

  // ── Knowledge Graph Stats ────────────────────────────────
  function renderGraph(data) {
    const body = $('#graph-body');
    const gs = data.graph_stats || {};
    const density = gs.edges > 0 && gs.nodes > 0 ? (gs.edges / (gs.nodes * (gs.nodes - 1) || 1)).toFixed(3) : '0.000';

    body.innerHTML = `
            <div class="graph-stats">
                <div class="stat-card">
                    <div class="stat-value">${gs.nodes || 0}</div>
                    <div class="stat-label">Concepts</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${gs.edges || 0}</div>
                    <div class="stat-label">Relationships</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${gs.multi_source || 0}</div>
                    <div class="stat-label">Multi-source verified</div>
                </div>
            </div>
            <p style="margin-top:14px;font-size:0.82rem;color:var(--text-muted)">
                Network density: ${density} · Multi-source edges indicate claims confirmed by independent sources, increasing confidence.
            </p>`;
  }

  // ── Scored Claims — with context sentences & source links ─
  function renderClaims(data) {
    const body = $('#claims-body');
    const claims = data.scored_claims || [];
    const urlMap = data.source_urls || {};

    if (!claims.length) {
      body.innerHTML = noDataHtml('No claims extracted');
      return;
    }

    let html = `<p style="margin-bottom:16px;font-size:0.82rem;color:var(--text-muted)">
            Evidence-scored claims ranked by confidence. Each claim is extracted from source text
            and scored on <strong>credibility</strong> (source quality), <strong>support</strong> (how many sources),
            <strong>diversity</strong> (source variety), and <strong>consistency</strong> (no contradictions).
        </p>`;

    claims.slice(0, 10).forEach((c, idx) => {
      const pct = Math.round(c.score * 100);
      const borderColor = c.score >= 0.6 ? 'var(--emerald)' : c.score >= 0.35 ? 'var(--cyan)' : 'var(--amber)';
      const confidence = c.score >= 0.6 ? 'High confidence' : c.score >= 0.35 ? 'Moderate confidence' : 'Low confidence';
      const confClass = c.score >= 0.6 ? 'emerald' : c.score >= 0.35 ? 'cyan' : 'amber';

      // Source links
      let sourceLinks = '';
      if (c.sources && c.sources.length) {
        const links = c.sources.map((s, i) => {
          const url = (c.source_urls && c.source_urls[i]) || urlMap[s] || '';
          if (url) {
            return `<a href="${esc(url)}" target="_blank" rel="noopener" class="claim-source-link">${esc(truncate(s, 50))}</a>`;
          }
          return `<span class="claim-source-text">${esc(truncate(s, 50))}</span>`;
        });
        sourceLinks = `<div class="claim-sources">${links.join(' · ')}</div>`;
      }

      // Original sentence context
      let sentenceHtml = '';
      if (c.sentence) {
        sentenceHtml = `<div class="claim-context"><span class="context-label">Original text:</span> "${esc(c.sentence)}"</div>`;
      }

      html += `
                <div class="claim-card" style="border-left-color: ${borderColor}; animation-delay: ${idx * 60}ms">
                    <div class="claim-score-row">
                        <span class="claim-score">${c.score.toFixed(3)}</span>
                        <div class="score-bar-bg">
                            <div class="score-bar-fill" style="width:${pct}%"></div>
                        </div>
                        <span class="insight-chip ${confClass}" style="font-size:0.68rem;padding:2px 8px">${confidence}</span>
                    </div>
                    <div class="claim-triple">
                        <span class="claim-subject">${esc(c.subject)}</span>
                        <span class="claim-relation">${esc(c.relation)}</span>
                        <span class="claim-object">${esc(c.object)}</span>
                    </div>
                    ${sentenceHtml}
                    <div class="claim-meta">
                        <span>Credibility: ${c.credibility.toFixed(2)}</span>
                        <span>Support: ${c.support.toFixed(2)}</span>
                        <span>Diversity: ${c.diversity.toFixed(2)}</span>
                        <span>${c.source_count} source(s)</span>
                    </div>
                    ${sourceLinks}
                </div>`;
    });

    body.innerHTML = html;
  }

  // ── Key Concepts ─────────────────────────────────────────
  function renderConcepts(data) {
    const body = $('#concepts-body');
    const concepts = data.key_concepts || [];

    if (!concepts.length) {
      body.innerHTML = noDataHtml('No concepts extracted');
      return;
    }

    let html = `<p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Central concepts ranked by how connected they are in the knowledge graph (degree centrality).</p>`;
    concepts.forEach((c, i) => {
      const pct = Math.round(c.ratio * 100);
      const medal = i === 0 ? '🥇' : i === 1 ? '🥈' : i === 2 ? '🥉' : '';
      html += `
                <div class="concept-item">
                    <span class="concept-name">${medal} ${esc(c.entity)}</span>
                    <div class="concept-bar-bg">
                        <div class="concept-bar-fill" style="width:${pct}%"></div>
                    </div>
                    <span class="concept-score">${c.score.toFixed(3)}</span>
                </div>`;
    });

    body.innerHTML = html;
  }

  // ── Topic Clusters ───────────────────────────────────────
  function renderClusters(data) {
    const body = $('#clusters-body');
    const clusters = data.clusters || [];

    if (!clusters.length) {
      body.innerHTML = noDataHtml('Not enough claims for clustering');
      return;
    }

    const COLORS = ['var(--cyan)', 'var(--violet)', 'var(--emerald)', 'var(--amber)', 'var(--rose)'];

    let html = `<p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Claims grouped by semantic similarity using greedy k-centre clustering.</p>`;

    clusters.forEach((cl, i) => {
      const color = COLORS[i % COLORS.length];
      let claimsHtml = '<ul class="cluster-claims">';
      (cl.claims || []).slice(0, 5).forEach((c) => {
        claimsHtml += `<li class="cluster-claim">
                    <span style="color:${color};font-weight:500">${esc(c.subject)}</span>
                    <span style="color:var(--text-muted);font-size:0.78rem"> →[${esc(c.relation)}]→ </span>
                    <span style="font-weight:500">${esc(c.object)}</span>
                    ${c.weight > 1 ? `<span style="color:var(--text-muted);font-size:0.72rem"> (×${c.weight})</span>` : ''}
                </li>`;
      });
      if (cl.size > 5) claimsHtml += `<li class="cluster-claim" style="color:var(--text-muted);font-style:italic">...and ${cl.size - 5} more claims</li>`;
      claimsHtml += '</ul>';

      html += `
                <div class="cluster-card" style="border-left:3px solid ${color}">
                    <div class="cluster-header">
                        <div class="cluster-num" style="background:${color}20;color:${color}">${i + 1}</div>
                        <span class="cluster-theme">${esc(cl.theme)}</span>
                        <span class="cluster-size">${cl.size} claims</span>
                    </div>
                    ${claimsHtml}
                </div>`;
    });

    body.innerHTML = html;
  }

  // ── Contradictions ───────────────────────────────────────
  function renderContradictions(data) {
    const body = $('#contradictions-body');
    const contras = data.contradictions || [];
    const urlMap = data.source_urls || {};

    if (!contras.length) {
      body.innerHTML = `
                <div class="no-data">
                    <div class="no-data-icon">✅</div>
                    <p>No direct contradictions detected across sources.</p>
                    <p style="font-size:0.78rem;color:var(--text-muted);margin-top:6px">This suggests general agreement in the retrieved literature.</p>
                </div>`;
      return;
    }

    let html = `<div style="padding:12px 16px;background:var(--rose-dim);border-radius:var(--radius-sm);margin-bottom:16px;font-size:0.88rem;color:var(--rose)">
            ⚠ ${contras.length} potential contradiction(s) detected — different sources make conflicting claims.
        </div>`;

    contras.forEach((c, i) => {
      // Build source links for each side
      const srcA = c.sources_a?.length ? c.sources_a[0] : '';
      const srcB = c.sources_b?.length ? c.sources_b[0] : '';
      const urlA = urlMap[srcA] || '';
      const urlB = urlMap[srcB] || '';
      const linkA = urlA ? `<a href="${esc(urlA)}" target="_blank" rel="noopener" class="claim-source-link">${esc(truncate(srcA, 55))}</a>` : (srcA ? `<span style="font-size:0.78rem;color:var(--text-muted)">${esc(truncate(srcA, 55))}</span>` : '');
      const linkB = urlB ? `<a href="${esc(urlB)}" target="_blank" rel="noopener" class="claim-source-link">${esc(truncate(srcB, 55))}</a>` : (srcB ? `<span style="font-size:0.78rem;color:var(--text-muted)">${esc(truncate(srcB, 55))}</span>` : '');

      html += `
                <div class="contradiction-card">
                    <div class="contradiction-num">#${i + 1} · confidence: ${c.confidence || 'N/A'}</div>
                    <div class="contradiction-side side-a">
                        <div style="font-size:0.72rem;font-weight:600;color:var(--cyan);margin-bottom:4px">CLAIM A</div>
                        <div>${esc(c.subject_a)} <span style="color:var(--text-muted)">→[${esc(c.relation_a)}]→</span> ${esc(c.object_a)}</div>
                        ${linkA ? `<div style="margin-top:4px">📄 ${linkA}</div>` : ''}
                    </div>
                    <div class="contradiction-vs">⚔️ contradicts</div>
                    <div class="contradiction-side side-b">
                        <div style="font-size:0.72rem;font-weight:600;color:var(--rose);margin-bottom:4px">CLAIM B</div>
                        <div>${esc(c.subject_b)} <span style="color:var(--text-muted)">→[${esc(c.relation_b)}]→</span> ${esc(c.object_b)}</div>
                        ${linkB ? `<div style="margin-top:4px">📄 ${linkB}</div>` : ''}
                    </div>
                </div>`;
    });

    body.innerHTML = html;
  }

  // ── Timeline ─────────────────────────────────────────────
  function renderTimeline(data) {
    const body = $('#timeline-body');
    const timeline = data.timeline || [];
    const dated = timeline.filter((t) => t.year);
    const undated = timeline.filter((t) => !t.year);
    const urlMap = data.source_urls || {};

    if (!dated.length) {
      body.innerHTML = noDataHtml('No temporal data available — try --no-cache for fresh results');
      return;
    }

    const years = dated.map((t) => t.year);
    const span = years.length > 1 ? `${Math.min(...years)} → ${Math.max(...years)}` : String(years[0]);
    const nDated = dated.reduce((s, t) => s + t.claims.length, 0);
    const nUndated = undated.reduce((s, t) => s + t.claims.length, 0);

    let html = `
            <p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">How understanding of this topic evolved over time, based on publication dates of source documents.</p>
            <div class="timeline-info">
                <div class="timeline-info-item">
                    <span class="timeline-info-label">Time span:</span>
                    <span class="timeline-info-value">${span}</span>
                </div>
                <div class="timeline-info-item">
                    <span class="timeline-info-label">Dated claims:</span>
                    <span class="timeline-info-value">${nDated} across ${dated.length} time point(s)</span>
                </div>
                ${nUndated ? `<div class="timeline-info-item"><span class="timeline-info-label">Undated:</span><span class="timeline-info-value">${nUndated} claims (Wikipedia / web)</span></div>` : ''}
            </div>`;

    const ERA_ICONS = {
      FOUNDATIONAL: '◆', EARLY: '▶', DEVELOPING: '▶▶',
      RECENT: '▶▶▶', LATEST: '★', CURRENT: '●', UNDATED: '·'
    };

    dated.forEach((entry) => {
      let claimsHtml = '<ul class="timeline-claims">';
      entry.claims.slice(0, 4).forEach((c) => {
        const src = c.sources?.[0] || '';
        const url = urlMap[src] || '';
        const srcLink = url ? `<a href="${esc(url)}" target="_blank" rel="noopener" class="claim-source-link" style="font-size:0.75rem">${esc(truncate(src, 45))}</a>` : (src ? `<span style="font-size:0.75rem;color:var(--text-muted)">${esc(truncate(src, 45))}</span>` : '');

        claimsHtml += `<li class="timeline-claim">
                    <span style="color:var(--cyan);font-weight:500">${esc(c.subject)}</span>
                    <span style="color:var(--text-muted);font-size:0.78rem"> →[${esc(c.relation)}]→ </span>
                    <span style="font-weight:500">${esc(c.object)}</span>
                    ${c.weight > 1 ? `<span style="color:var(--amber);font-size:0.72rem"> (×${c.weight})</span>` : ''}
                    ${srcLink ? `<div style="margin-top:2px">↳ ${srcLink}</div>` : ''}
                </li>`;
      });
      if (entry.claims.length > 4) claimsHtml += `<li class="timeline-claim" style="color:var(--text-muted);font-style:italic">...and ${entry.claims.length - 4} more</li>`;
      claimsHtml += '</ul>';

      html += `
                <div class="timeline-entry">
                    <div class="timeline-dot"><div class="timeline-dot-inner"></div></div>
                    <div class="timeline-year">${ERA_ICONS[entry.era_label] || '·'} ${entry.year}</div>
                    <div class="timeline-era">${entry.era_label}</div>
                    ${claimsHtml}
                </div>`;
    });

    body.innerHTML = html;
  }

  // ── Heatmap ──────────────────────────────────────────────
  function renderHeatmap(data) {
    const body = $('#heatmap-body');
    const zones = data.heatmap || [];

    if (!zones.length) {
      body.innerHTML = noDataHtml('No heatmap data');
      return;
    }

    let html = `<p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Research dimensions mapped to show which areas have strong evidence vs gaps, adapted to your query type.</p>`;

    zones.forEach((z) => {
      const pct = Math.round(z.coverage * 100);
      let level = 'none';
      if (z.coverage >= 0.75) level = 'strong';
      else if (z.coverage >= 0.50) level = 'good';
      else if (z.coverage >= 0.25) level = 'moderate';
      else if (z.coverage >= 0.08) level = 'sparse';

      const statusIcon = level === 'strong' ? '✅' : level === 'good' ? '✅' : level === 'moderate' ? '⚠️' : level === 'sparse' ? '⚠️' : '❌';

      html += `
                <div class="heatmap-zone">
                    <span class="zone-icon">${statusIcon}</span>
                    <span class="zone-name">${esc(z.name)}</span>
                    <div class="zone-bar-bg">
                        <div class="zone-bar-fill ${level}" style="width:${Math.max(pct, 2)}%"></div>
                    </div>
                    <span class="zone-label ${level}">${level === 'none' ? 'Not covered' : level.charAt(0).toUpperCase() + level.slice(1)}</span>
                </div>`;
      if (z.top_claim && z.coverage >= 0.08) {
        html += `<div style="padding:4px 16px 8px 16px;font-size:0.78rem;color:var(--text-muted)">↳ Top claim: "${esc(truncate(z.top_claim, 80))}"</div>`;
      }
    });

    // Summary
    const strong = zones.filter(z => z.coverage >= 0.50);
    const sparse = zones.filter(z => z.coverage < 0.08);
    if (strong.length || sparse.length) {
      html += '<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--glass-border);font-size:0.82rem">';
      if (strong.length) html += `<div style="color:var(--emerald);margin-bottom:6px">✓ Well-covered: ${strong.map(z => z.name).join(', ')}</div>`;
      if (sparse.length) html += `<div style="color:var(--rose)">✗ Missing/sparse: ${sparse.map(z => z.name).join(', ')}</div>`;
      html += '</div>';
    }

    body.innerHTML = html;
  }

  // ── Knowledge Gaps ───────────────────────────────────────
  function renderGaps(data) {
    const body = $('#gaps-body');
    const gaps = data.gaps || {};

    const cov = gaps.coverage_score || 0;
    const covPct = Math.round(cov * 100);
    const covClass = cov >= 0.7 ? 'good' : cov >= 0.4 ? 'warn' : 'bad';
    const covLabel = cov >= 0.7 ? 'Well-covered' : cov >= 0.4 ? 'Partially covered' : 'Significant gaps';

    let html = `
            <p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Analysis of what the retrieved literature does NOT answer. Expected research questions are compared against extracted claims to identify gaps.</p>
            <div class="gaps-overview">
                <div class="gap-stat">
                    <div class="gap-stat-value ${covClass}">${covPct}%</div>
                    <div class="gap-stat-label">Coverage<br><span style="font-size:0.65rem">${covLabel}</span></div>
                </div>
                <div class="gap-stat">
                    <div class="gap-stat-value ${gaps.total_gap_count > 5 ? 'bad' : gaps.total_gap_count > 2 ? 'warn' : 'good'}">${gaps.total_gap_count || 0}</div>
                    <div class="gap-stat-label">Total Gaps</div>
                </div>
                <div class="gap-stat">
                    <div class="gap-stat-value" style="color:var(--text-primary);font-size:1rem">${esc(gaps.core_topic || '')}</div>
                    <div class="gap-stat-label">Core Topic</div>
                </div>
            </div>`;

    const unanswered = gaps.unanswered_questions || [];
    if (unanswered.length) {
      html += `<div class="gap-subtitle">❓ Research Questions (${unanswered.length})</div>
            <p style="font-size:0.78rem;color:var(--text-muted);margin-bottom:10px">These questions could not be answered by the retrieved sources. Searching these topics directly may fill the gaps.</p>`;
      unanswered.forEach((q) => {
        const barW = Math.round(q.coverage * 100);
        html += `
                    <div class="gap-question">
                        <div class="gap-question-text">${esc(q.question)}</div>
                        <div style="display:flex;align-items:center;gap:8px;margin-top:6px">
                            <div class="score-bar-bg" style="flex:1;height:4px">
                                <div class="score-bar-fill" style="width:${barW}%;background:var(--amber)"></div>
                            </div>
                            <span class="gap-question-coverage">${(q.coverage * 100).toFixed(1)}% match</span>
                        </div>
                        ${q.closest && !q.closest.includes('no claims') ? `<div style="font-size:0.75rem;color:var(--text-muted);margin-top:4px">Nearest claim: "${esc(truncate(q.closest, 70))}"</div>` : ''}
                    </div>`;
      });
    } else {
      html += `<div style="padding:16px;text-align:center;color:var(--emerald)">✓ All expected research questions have coverage in the retrieved literature.</div>`;
    }

    const dangling = gaps.dangling_entities || [];
    if (dangling.length) {
      html += `<div class="gap-subtitle">🔗 Unexplained Concepts (${dangling.length})</div>
            <p style="font-size:0.78rem;color:var(--text-muted);margin-bottom:10px">These concepts appear in claims but have no further explanation. Search them to fill the gaps.</p>`;
      dangling.forEach((e) => {
        html += `<div class="gap-entity">• <strong>${esc(e)}</strong></div>`;
      });
    }

    const sparse = gaps.sparse_zones || [];
    if (sparse.length) {
      html += `<div class="gap-subtitle">📭 Under-researched Areas (${sparse.length})</div>`;
      sparse.forEach((z) => {
        html += `<div class="gap-zone">• ${esc(z)}</div>`;
      });
    }

    body.innerHTML = html;
  }

  // ── Recommended Reading ──────────────────────────────────
  function renderRecommendedReads(data) {
    const body = $('#reads-body');
    const reads = data.recommended_reads || [];

    if (!reads.length) {
      body.innerHTML = noDataHtml('No reading recommendations available');
      return;
    }

    const SOURCE_ICONS = {
      arxiv: '📄', semantic_scholar: '📄',
      wikipedia: '📖', web: '🌐',
    };

    let html = `<p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">Top sources ranked by relevance — start your deep dive here.</p>`;

    reads.forEach((r, i) => {
      const icon = SOURCE_ICONS[r.source] || '📄';
      const yearStr = r.year ? ` (${r.year})` : '';
      const labelTag = r.label || r.source;

      const titleContent = r.url
        ? `<a href="${esc(r.url)}" target="_blank" rel="noopener" class="source-link">${esc(r.title)}</a>`
        : `<span>${esc(r.title)}</span>`;

      html += `
        <div class="read-card" style="animation-delay:${i * 60}ms">
          <div class="read-num">${i + 1}</div>
          <div class="read-content">
            <div class="read-title">${icon} ${titleContent}${yearStr}</div>
            <div class="read-label"><span class="source-tag ${r.source}">${labelTag}</span></div>
            ${r.snippet ? `<div class="read-snippet">"${esc(truncate(r.snippet, 200))}"</div>` : ''}
            ${r.url ? `<div class="read-url">🔗 ${esc(r.url)}</div>` : ''}
          </div>
        </div>`;
    });

    body.innerHTML = html;
  }

  // ── Evaluation ───────────────────────────────────────────
  function renderEval(data) {
    const body = $('#eval-body');
    const ev = data.evaluation || {};
    const overall = ev.overall || 0;
    const overallPct = Math.round(overall * 100);
    const overallLabel = overall >= 0.7 ? 'Strong' : overall >= 0.5 ? 'Moderate' : overall >= 0.3 ? 'Weak' : 'Poor';
    const overallColor = overall >= 0.7 ? 'var(--emerald)' : overall >= 0.5 ? 'var(--cyan)' : overall >= 0.3 ? 'var(--amber)' : 'var(--rose)';

    let html = `
            <p style="margin-bottom:14px;font-size:0.82rem;color:var(--text-muted)">RAGAS-inspired reference-free quality metrics. No ground truth needed — evaluates internal consistency and coverage.</p>
            <div class="eval-overall">
                <div class="eval-overall-label">Overall Quality Score</div>
                <div class="eval-overall-score" style="background:none;-webkit-text-fill-color:${overallColor};color:${overallColor}">${overall.toFixed(3)}</div>
                <div style="font-size:0.82rem;color:var(--text-muted);margin-top:6px">${overallLabel} · ${overallPct}%</div>
                <div class="score-bar-bg" style="max-width:300px;margin:12px auto 0;height:6px">
                    <div class="score-bar-fill" style="width:${overallPct}%"></div>
                </div>
            </div>`;

    const metrics = [
      { key: 'retrieval_relevance', label: 'Retrieval Relevance', desc: 'How well do docs match the query?' },
      { key: 'claim_groundedness', label: 'Claim Groundedness', desc: 'Are claims supported by source text?' },
      { key: 'source_coverage', label: 'Source Coverage', desc: 'How diverse are the sources?' },
      { key: 'graph_density', label: 'Graph Density', desc: 'How rich is the knowledge graph?' },
      { key: 'claim_confidence', label: 'Claim Confidence', desc: 'Average evidence score across claims' },
    ];

    metrics.forEach((m) => {
      const metric = ev[m.key] || {};
      const score = metric.score || 0;
      const pct = Math.round(score * 100);
      const verdict = (metric.verdict || 'poor').toLowerCase();

      html += `
                <div class="eval-metric">
                    <div style="min-width:160px">
                        <div class="eval-metric-name">${m.label}</div>
                        <div style="font-size:0.7rem;color:var(--text-muted)">${m.desc}</div>
                    </div>
                    <div class="eval-bar-bg">
                        <div class="eval-bar-fill" style="width:${pct}%"></div>
                    </div>
                    <span class="eval-score">${score.toFixed(3)}</span>
                    <span class="eval-verdict ${verdict}">${metric.verdict || 'Poor'}</span>
                </div>`;
      if (metric.detail) {
        html += `<div style="padding:0 16px 8px 176px;font-size:0.72rem;color:var(--text-muted)">${esc(metric.detail)}</div>`;
      }
    });

    body.innerHTML = html;
  }

  // ── History ──────────────────────────────────────────────
  function saveToHistory(query) {
    const hist = getHistory();
    const idx = hist.findIndex((h) => h.query === query);
    if (idx !== -1) hist.splice(idx, 1);
    hist.unshift({ query, time: new Date().toISOString() });
    if (hist.length > 20) hist.pop();
    localStorage.setItem('ag_history', JSON.stringify(hist));
    renderHistory();
  }

  function getHistory() {
    try { return JSON.parse(localStorage.getItem('ag_history') || '[]'); }
    catch { return []; }
  }

  function renderHistory() {
    const hist = getHistory();
    if (!hist.length) {
      historyList.innerHTML = '<div class="history-empty">No search history yet</div>';
      return;
    }

    let html = '';
    hist.forEach((h) => {
      const time = new Date(h.time);
      const relative = timeAgo(time);
      html += `
                <div class="history-item" data-query="${escAttr(h.query)}">
                    ${esc(h.query)}
                    <div class="history-time">${relative}</div>
                </div>`;
    });

    historyList.innerHTML = html;

    historyList.querySelectorAll('.history-item').forEach((el) => {
      el.addEventListener('click', () => {
        searchInput.value = el.dataset.query;
        historyPanel.classList.remove('open');
        startSearch();
      });
    });
  }

  function toggleHistory() {
    historyPanel.classList.toggle('open');
  }

  // ── Utilities ────────────────────────────────────────────
  function esc(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = String(str);
    return div.innerHTML;
  }

  function escAttr(str) {
    return String(str).replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function truncate(str, max) {
    if (!str) return '';
    return str.length > max ? str.slice(0, max) + '…' : str;
  }

  function noDataHtml(msg, icon) {
    return `<div class="no-data"><div class="no-data-icon">${icon || '📭'}</div><p>${esc(msg)}</p></div>`;
  }

  function timeAgo(date) {
    const seconds = Math.floor((new Date() - date) / 1000);
    if (seconds < 60) return 'just now';
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.floor(hours / 24);
    return `${days}d ago`;
  }

  // ── Boot ─────────────────────────────────────────────────
  document.addEventListener('DOMContentLoaded', init);
})();
