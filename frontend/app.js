const API_BASE = (window.API_BASE || "").replace(/\/+$/, "");

const $ = id => document.getElementById(id);
const healthPill     = $('healthPill');
const uploadStatus   = $('uploadStatus');
const searchStatus   = $('searchStatus');
const answerBox      = $('answerBox');
const resultsBox     = $('resultsBox');
const traceBox       = $('traceBox');
const modeSelect     = $('modeSelect');
const topKFinalInput = $('topKFinalInput');
const docsBox        = $('docsBox');
const sourceSelect   = $('sourceSelect');
const confidenceBox  = $('confidenceBox');
const queryInput     = $('queryInput');

const DASH = '—';
const MAX_RETRIES = 3;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const IN_PROGRESS = new Set(['queued', 'processing', 'indexing']);

// Escape anything that comes from users or documents before it touches
// innerHTML: filenames and chunk text are attacker-controlled on a public
// deployment (an uploaded file could otherwise inject script).
function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

function isRetryable(status) {
  return status === 502 || status === 503 || status === 504;
}

function errorMessage(body, status) {
  if (typeof body?.error?.message === 'string') return body.error.message;
  if (Array.isArray(body?.detail)) {
    const labels = {question:'Question', top_k_dense:'Top results', top_k_sparse:'Top results',
      top_k_fused:'Top results', top_k_final:'Final k', retrieval_mode:'Retrieval mode', source:'Source'};
    return [...new Set(body.detail.map(item => {
      const key = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : '';
      return (labels[key] || 'Request') + ': ' + (item.msg || 'Invalid value');
    }))].join('; ');
  }
  return typeof body?.detail === 'string' ? body.detail : 'Request failed (' + status + ')';
}

async function api(path, options, attempt = 1, maxRetries = MAX_RETRIES) {
  let res, body;
  try {
    res = await fetch(API_BASE + path, options);
    const ct = res.headers.get('content-type') || '';
    body = ct.includes('application/json') ? await res.json() : await res.text();
  } catch (err) {
    if (attempt < maxRetries) {
      await sleep(3000 + attempt * 4000);
      return api(path, options, attempt + 1, maxRetries);
    }
    throw err;
  }
  if (isRetryable(res.status) && attempt < maxRetries) {
    await sleep(3000 + attempt * 4000);
    return api(path, options, attempt + 1, maxRetries);
  }
  if (res.status === 429) {
    const retryAfter = res.headers.get('Retry-After') || '';
    throw new Error('Too many requests. ' + (retryAfter ? 'Retry after ' + retryAfter + 's.' : 'Please wait and try again.'));
  }
  if (!res.ok) throw new Error(errorMessage(body, res.status));
  return body;
}

function statusClass(s) {
  if (s === 'complete' || s === 'indexed') return 'ok';
  if (IN_PROGRESS.has(s)) return 'indexing';
  if (s === 'failed' || s === 'error') return 'fail';
  return 'muted';
}

function safeText(v) {
  if (v === null || v === undefined || v === '' || v === 'undefined' || v === 'null' || v === 'NaN') return DASH;
  return String(v);
}

function pct(v) {
  return typeof v === 'number' ? (v * 100).toFixed(0) + '%' : DASH;
}

function renderDocs(docs) {
  const selected = sourceSelect.value;
  docsBox.innerHTML = '';
  sourceSelect.innerHTML = '<option value="">All</option>';
  if (!docs.length) {
    docsBox.innerHTML = '<div class="muted">No documents yet. Upload a PDF, TXT or MD file to get started.</div>';
    return;
  }
  const sources = new Set();
  docs.forEach(doc => {
    if (doc.status === 'complete' || doc.status === 'indexed') sources.add(doc.filename);
    const el = document.createElement('div');
    el.className = 'doc';
    const hasPct = doc.progress_pct !== null && doc.progress_pct !== undefined;
    const chunksText = doc.total_chunks
      ? doc.chunks_indexed + '/' + doc.total_chunks + ' chunks' + (hasPct ? ' (' + Math.round(doc.progress_pct) + '%)' : '')
      : (doc.chunks_indexed ?? 0) + ' chunks';
    const progressBar = (hasPct && IN_PROGRESS.has(doc.status))
      ? '<div class="progress-bar-container"><div class="progress-bar-fill" style="width:' + Math.min(100, Math.max(0, Number(doc.progress_pct) || 0)) + '%;"></div></div>'
      : '';
    el.innerHTML =
      '<div class="doc-top">' +
        '<strong class="doc-name">' + esc(doc.filename) + '</strong>' +
        '<span class="pill ' + statusClass(doc.status) + '">' + esc(doc.status) + ' · ' + esc(chunksText) + '</span>' +
      '</div>' +
      progressBar +
      '<div class="muted" style="margin-top:4px;">' + esc(doc.message) + '</div>' +
      '<div style="margin-top:8px">' +
        '<button class="danger" ' + (IN_PROGRESS.has(doc.status) ? 'disabled title="Wait for indexing to finish" ' : '') +
          'data-delete-id="' + esc(doc.document_id) + '" data-filename="' + esc(doc.filename) + '">Delete</button>' +
      '</div>' +
      (doc.error ? '<div class="fail" style="margin-top:8px">' + esc(doc.error) + '</div>' : '');
    docsBox.appendChild(el);
  });
  [...sources].sort().forEach(src => {
    const opt = document.createElement('option');
    opt.value = opt.textContent = src;
    sourceSelect.appendChild(opt);
  });
  // Keep the user's source filter across the 30s auto-refresh.
  if (selected && sources.has(selected)) sourceSelect.value = selected;
}

function renderConfidence(conf, inference) {
  if (inference) {
    const state = inference.grounding_status;
    if (state === 'not_document_grounded') {
      confidenceBox.textContent = 'General knowledge: API LLM answer, not supported by the uploaded documents.';
      return;
    }
    confidenceBox.textContent = state === 'source_rule_checked'
      ? 'Source rule checked. See the quoted premises below.'
      : state === 'model_checked'
      ? 'Local model checked the source evidence. This is not a confidence score.'
      : 'No checked factual answer. See the answer status above.';
    return;
  }
  if (!conf) { confidenceBox.innerHTML = '<div class="muted">' + DASH + '</div>'; return; }
  const level = String(conf.level || 'unknown');
  const color = level === 'high' ? 'ok' : level === 'medium' ? '' : 'fail';
  const abstain = conf.abstention_flag ? ' · <span class="fail">Abstained</span>' : '';
  confidenceBox.innerHTML =
    '<div class="doc-top">' +
      '<span class="pill ' + color + '">' + esc(level.charAt(0).toUpperCase() + level.slice(1)) + '</span>' +
      '<strong>' + pct(conf.overall_score) + '</strong>' +
      abstain +
    '</div>' +
    '<div class="muted">Retrieval: ' + pct(conf.retrieval_confidence) +
      ' · Grounding: ' + pct(conf.grounding_confidence) + '</div>';
}

// Presentation only: extract one explicitly requested table field from one
// checked source excerpt. Ambiguous and compound requests retain the full answer.
function conciseTableAnswer(data, question) {
  const claims = data.inference?.grounding?.claims || [];
  if (data.status !== 'answered' || claims.length !== 1 ||
      claims[0].attestation !== 'source_excerpt' ||
      /\b(and|or|both|compare|difference|why|how)\b/i.test(question)) return null;
  const text = claims[0].text || '';
  if (!/Table\s+\d+,\s*row\s+\d+\./i.test(text)) return null;
  const normalize = value => value.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const query = ' ' + normalize(question) + ' ';
  const matches = text.split(';').flatMap(field => {
    const colon = field.indexOf(':');
    if (colon < 0) return [];
    const label = normalize(field.slice(0, colon));
    const value = field.slice(colon + 1).trim();
    return label.split(' ').length >= 2 && query.includes(' ' + label + ' ') && value
      ? [value] : [];
  });
  if (matches.length !== 1) return null;
  const refs = [...new Set((claims[0].evidence || []).map(p => p.context_index))];
  if (!refs.length || refs.some(i => !Number.isInteger(i) || i < 1)) return null;
  return matches[0] + ' ' + refs.map(i => '[' + i + ']').join('');
}

function renderAnswer(data, question) {
  const original = data.answer || 'No answer returned.';
  const compact = data.inference?.presentation ? null : conciseTableAnswer(data, question);
  let notice = data.status === 'insufficient_context' ? 'Not enough supporting evidence in the selected documents.\n\n' : '';
  if (data.status === 'failed') notice = 'Answer unavailable: inference or evidence check failed.\n\n';
  else if (!data.inference && ['extractive', 'context_only'].includes(data.answer_mode))
    notice = 'Extracted source text; check that it answers your question.\n\n';
  else if (data.answer_mode !== 'general_knowledge' && data.status === 'answered' && data.inference &&
      !['model_checked', 'source_rule_checked'].includes(data.inference.grounding_status))
    notice = 'Semantic verification pending.\n\n';
  answerBox.textContent = notice + (compact || original);
  if ((compact || original).includes('**'))
    answerBox.innerHTML = esc(notice + (compact || original)).replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  if (compact || data.inference?.presentation?.original_answer) {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = 'Original verified answer';
    const body = document.createElement('div');
    body.textContent = data.inference?.presentation?.original_answer || original;
    details.append(summary, body);
    answerBox.appendChild(details);
  }
}

function renderReferencePhotos(data) {
  const panel = $('referencePanel');
  const container = $('referencePhotos');
  container.replaceChildren();
  panel.hidden = true;
  if (data.status !== 'answered') return;
  const seen = new Set();
  const chunks = data.retrieved_chunks || [];
  for (const claim of data.inference?.grounding?.claims || []) {
    for (const proof of claim.evidence || []) {
      const chunk = chunks[proof.context_index - 1];
      if (!chunk || chunk.source !== proof.source || chunk.page !== proof.page) continue;
      const id = chunk.metadata?.document_id || String(chunk.chunk_id || '').split(':')[0];
      const page = proof.page;
      if (!/^[a-f0-9]{32}$/.test(id) || !Number.isInteger(page) || page < 1) continue;
      const url = API_BASE + '/v1/documents/' + id + '/evidence/' + page + '/assets/page-' + page + '.png';
      if (seen.has(url)) continue;
      seen.add(url);
      const figure = document.createElement('figure');
      const caption = document.createElement('figcaption');
      caption.textContent = '[' + proof.context_index + '] ' + proof.source + ' · page ' + page;
      const link = document.createElement('a');
      link.href = url; link.target = '_blank'; link.rel = 'noopener';
      link.setAttribute('aria-label', 'Open original reference: ' + caption.textContent);
      const image = document.createElement('img');
      image.src = url; image.alt = 'Original PDF page: ' + caption.textContent;
      image.loading = 'lazy';
      image.style.cssText = 'display:block;max-width:100%;max-height:360px;object-fit:contain;margin:12px auto';
      image.addEventListener('error', () => {
        image.hidden = true;
        caption.textContent += ' · Preview unavailable';
      });
      link.appendChild(image); figure.append(caption, link); container.appendChild(figure);
    }
  }
  panel.hidden = seen.size === 0;
}

function renderCitationHighlights(data) {
  // Show the cited page even when this chunk has no highlight_boxes (an
  // older index from before this feature, or a table/OCR chunk that's out
  // of scope for highlighting) — a plain page beats showing nothing.
  const citations = (data.citations || []).filter(c => c.chunk_id && c.page);
  if (!citations.length) return null;
  const wrap = document.createElement('div');
  const seen = new Set();
  citations.forEach(c => {
    const id = String(c.chunk_id).split(':')[0];
    if (!/^[a-f0-9]{32}$/.test(id)) return;
    const key = id + '-' + c.page;
    if (seen.has(key)) return;
    seen.add(key);
    const matches = citations.filter(other =>
      String(other.chunk_id).split(':')[0] === id && other.page === c.page);
    const boxes = matches.flatMap(m => m.highlight_boxes || []);
    const url = API_BASE + '/v1/documents/' + id + '/evidence/' + c.page + '/assets/page-' + c.page + '.png';
    const figure = document.createElement('figure');
    figure.className = 'evidence-highlight';
    const caption = document.createElement('figcaption');
    caption.textContent = safeText(c.source) + ' · page ' + c.page +
      (boxes.length ? ' — answer drawn from the highlighted lines' : ' — answer drawn from this page');
    const frame = document.createElement('div');
    frame.className = 'evidence-frame';
    const image = document.createElement('img');
    image.src = url;
    image.alt = 'Original PDF page: ' + caption.textContent;
    image.loading = 'lazy';
    image.addEventListener('error', () => { figure.hidden = true; });
    frame.appendChild(image);
    boxes.forEach(box => {
      const [x0, y0, x1, y1] = box;
      const mark = document.createElement('div');
      mark.className = 'evidence-mark';
      mark.style.left = (x0 * 100) + '%';
      mark.style.top = (y0 * 100) + '%';
      mark.style.width = ((x1 - x0) * 100) + '%';
      mark.style.height = ((y1 - y0) * 100) + '%';
      frame.appendChild(mark);
    });
    figure.append(caption, frame);
    wrap.appendChild(figure);
  });
  return wrap.children.length ? wrap : null;
}

function renderChunks(data) {
  renderReferencePhotos(data);
  resultsBox.innerHTML = '';
  const highlights = renderCitationHighlights(data);
  if (highlights) resultsBox.appendChild(highlights);
  const chunks = data.retrieved_chunks || [];
  if (!chunks.length) {
    resultsBox.appendChild(Object.assign(document.createElement('div'),
      {className: 'muted', textContent: 'No matching chunks found.'}));
    return;
  }
  const diagnostics = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'Retrieved passages (' + chunks.length + ')';
  diagnostics.appendChild(summary);
  chunks.forEach((c, i) => {
    const card = document.createElement('div');
    card.className = 'result';
    const pageStr = c.page ? ' · page ' + esc(c.page) : '';
    const scoreStr = typeof c.score === 'number' ? c.score.toFixed(4) : esc(c.score);
    card.innerHTML =
      '<div class="result-head">' +
        '<div>#' + (i + 1) + ' · ' + esc(safeText(c.source)) + pageStr + '</div>' +
        '<span class="pill">Score: ' + scoreStr + '</span>' +
      '</div>' +
      '<div class="result-text">' + esc(safeText(c.text)) + '</div>';
    diagnostics.appendChild(card);
  });
  (data.inference?.grounding?.claims || []).forEach(claim => {
    const card = document.createElement('div');
    card.className = 'result';
    const title = document.createElement('div');
    title.textContent = 'Claim evidence · ' + claim.text;
    card.appendChild(title);
    (claim.evidence || []).forEach(proof => {
      const quote = document.createElement('div');
      quote.className = 'result-text';
      quote.textContent = '[' + proof.context_index + '] ' + proof.source +
        ' · page ' + proof.page + (proof.quote ? '\n“' + proof.quote + '”' : '\nAttached image evidence');
      card.appendChild(quote);
    });
    resultsBox.appendChild(card);
  });
  const checkedImages = new Set((data.inference?.grounding?.claims || [])
    .flatMap(claim => claim.evidence || []).filter(proof => proof.image_sha256).map(proof => proof.url));
  (data.inference?.visual_evidence || []).forEach(ref => {
    if (data.inference?.grounding_status && !checkedImages.has(ref.url)) return;
    if (checkedImages.size && !checkedImages.has(ref.url)) return;
    if (!/^\/v1\/documents\/[a-f0-9]+\/evidence\/\d+\/assets\/page-\d+(?:-(?:region|table)-\d+)?\.png$/.test(ref.url || '')) return;
    const card = document.createElement('div');
    card.className = 'result';
    const title = document.createElement('div');
    title.textContent = 'Image evidence [' + ref.context_index + '] · ' + ref.source + ' · page ' + ref.page;
    const image = document.createElement('img');
    image.src = API_BASE + ref.url;
    image.alt = title.textContent;
    image.loading = 'lazy';
    image.style.cssText = 'max-width:100%;max-height:650px;object-fit:contain;margin-top:12px';
    card.append(title,image);
    resultsBox.appendChild(card);
  });
  resultsBox.appendChild(diagnostics);
}

function traceStage(label, items, meta) {
  if (!items || !items.length) return '';
  const extra = meta && items[0] && items[0].metadata && items[0].metadata[meta];
  return '<div class="trace-row"><span class="trace-label">' + label + '</span>' +
       '<span class="trace-val">' + items.length + (extra ? ' · ' + esc(extra) : '') + '</span></div>';
}

function renderTrace(trace) {
  if (!trace) { traceBox.innerHTML = '<div class="muted">' + DASH + '</div>'; return; }
  let html = '';
  html += traceStage('Dense', trace.dense);
  html += traceStage('BM25', trace.bm25);
  html += traceStage('Hybrid RRF', trace.rrf);
  html += traceStage('Reranker', trace.reranker, 'reranker_status');
  traceBox.innerHTML = html || '<div class="muted">' + DASH + '</div>';
}

function setHealth(text, cls) {
  healthPill.textContent = text;
  healthPill.className = 'pill' + (cls ? ' ' + cls : '');
}

let apiReady = false;
async function loadHealth() {
  if (!apiReady) setHealth('Connecting… (a sleeping server can take ~1 min to wake)', 'indexing');
  try {
    // Extra retries on the first call to ride out a Render cold start.
    const d = await api('/health', undefined, 1, apiReady ? MAX_RETRIES : 8);
    apiReady = true;
    const inference = d.inference;
    setHealth('API online · ' + d.embedding_backend + (inference
      ? ' · local model ' + inference.state
      : (d.answer_model ? ' · answer model configured' : ' · local extraction only')),
      inference && inference.state !== 'available' ? 'indexing' : 'ok');
  } catch (e) {
    apiReady = false;
    setHealth('API unreachable · ' + e.message, 'fail');
  }
}

async function loadDocuments() {
  try {
    renderDocs(await api('/documents'));
  } catch (e) {
    docsBox.innerHTML = '<div class="fail">' + esc(e.message) + '</div>';
  }
}

// Poll one upload until ingestion finishes (large PDFs can take minutes).
async function pollSingleDocProgress(docId) {
  for (let attempt = 0; attempt < 200; attempt++) {
    await sleep(3000);
    let doc;
    try {
      doc = await api('/documents/' + docId);
    } catch (e) {
      continue;
    }
    await loadDocuments();
    if (IN_PROGRESS.has(doc.status)) {
      uploadStatus.textContent = doc.filename + ': ' + (doc.message || doc.status);
      continue;
    }
    uploadStatus.textContent = doc.status === 'complete'
      ? doc.filename + ' is ready. Ask a question about it.'
      : doc.filename + ' ' + doc.status + (doc.error ? ': ' + doc.error : '.');
    return;
  }
  uploadStatus.textContent = 'Indexing is taking longer than expected. Refresh Documents to see its current status.';
}

async function deleteDoc(documentId, filename) {
  if (!confirm('Delete "' + filename + '" and remove its indexed chunks?')) return;
  try {
    await api('/documents/' + documentId, { method: 'DELETE' });
    await loadDocuments();
    uploadStatus.textContent = filename + ' deleted.';
  } catch (e) {
    uploadStatus.textContent = 'Delete failed: ' + e.message;
  }
}

docsBox.addEventListener('click', e => {
  const btn = e.target.closest('[data-delete-id]');
  if (btn) deleteDoc(btn.dataset.deleteId, btn.dataset.filename);
});

$('uploadBtn').addEventListener('click', async () => {
  const file = $('fileInput').files[0];
  if (!file) { uploadStatus.textContent = 'Choose a file first.'; return; }
  $('uploadBtn').disabled = true;
  uploadStatus.textContent = 'Uploading ' + file.name + '…';
  try {
    const fd = new FormData();
    fd.append('file', file);
    const d = await api('/upload', { method: 'POST', body: fd });
    uploadStatus.textContent = d.filename + ' queued. Indexing…';
    $('fileInput').value = '';
    await loadDocuments();
    pollSingleDocProgress(d.document_id);
  } catch (e) {
    uploadStatus.textContent = 'Upload failed: ' + e.message;
  } finally {
    $('uploadBtn').disabled = false;
  }
});

async function runSearch() {
  if ($('searchBtn').disabled) return;
  const question = queryInput.value.trim();
  const top_k    = Number($('topKInput').value || 10);
  const top_k_final = Number(topKFinalInput.value || 5);
  const mode     = modeSelect.value;
  const source   = sourceSelect.value;
  if (!question) { searchStatus.textContent = 'Type a question first.'; return; }
  if (question.length > 2000) { searchStatus.textContent = 'Question must be 2000 characters or fewer.'; return; }
  if (!Number.isInteger(top_k) || top_k < 1 || top_k > 50) {
    searchStatus.textContent = 'Top results must be a whole number from 1 to 50.'; return;
  }
  if (!Number.isInteger(top_k_final) || top_k_final < 1 || top_k_final > 20) {
    searchStatus.textContent = 'Final k must be a whole number from 1 to 20.'; return;
  }
  $('searchBtn').disabled = true;
  answerBox.textContent = 'Checking your question against the selected documents…';
  $('referencePanel').hidden = true;
  $('referencePhotos').replaceChildren();
  resultsBox.innerHTML = '';
  confidenceBox.textContent = DASH;
  traceBox.textContent = DASH;
  answerBox.setAttribute('aria-busy', 'true');
  const started = Date.now();
  searchStatus.textContent = 'Searching and checking evidence…';
  const timer = setInterval(() => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    searchStatus.textContent = 'Searching and checking evidence… ' + seconds + 's' +
      (seconds >= 15 ? ' · Image questions can take longer.' : '');
  }, 1000);
  try {
    const payload = {
      question: question,
      retrieval_mode: mode,
      top_k_dense: top_k,
      top_k_sparse: top_k,
      top_k_fused: top_k,
      top_k_final: top_k_final,
    };
    if (source) payload.source = source;
    const d = await api('/v1/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }, 1, 1);
    renderAnswer(d, question);
    renderChunks(d);
    renderConfidence(d.confidence, d.inference);
    renderTrace(d.retrieval_trace);
    searchStatus.textContent = 'Status: ' + d.status;
  } catch (e) {
    searchStatus.textContent = 'Search failed: ' + e.message;
    answerBox.textContent = '';
    resultsBox.innerHTML = '';
    traceBox.innerHTML = '';
    confidenceBox.innerHTML = '';
  } finally {
    clearInterval(timer);
    answerBox.setAttribute('aria-busy', 'false');
    $('searchBtn').disabled = false;
  }
}

$('searchBtn').addEventListener('click', runSearch);

// Enter searches; Shift+Enter inserts a newline.
queryInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    runSearch();
  }
});

// "Final k" only applies to the reranker.
function syncModeControls() {
  topKFinalInput.disabled = modeSelect.value !== 'hybrid_rerank';
}
modeSelect.addEventListener('change', syncModeControls);
syncModeControls();

$('refreshBtn').addEventListener('click', loadDocuments);

loadHealth().then(loadDocuments);
setInterval(loadHealth, 30000);
setInterval(loadDocuments, 30000);
