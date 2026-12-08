# Local PDF RAG debugging and acceptance plan

Date: 30 November 2026

Update: the user supplied five PDFs. Current corpus results and revised phase
status are in [USER_PDF_CORPUS_REPORT.md](USER_PDF_CORPUS_REPORT.md). The controlled
fixture results below describe the initial baseline, before real-corpus repairs.

The assistant performs uploads, questions, automated tests, browser tests, repairs,
and retests. The user supplies the four representative PDFs. A green unit suite
alone does not establish that text, tables, and images are understood correctly.

## Current evidence

Local app: http://127.0.0.1:9826

The debugging instance uses `DATA_DIR=data/local_debug`; existing user uploads and
indexes were preserved. The project runs with `.venv/Scripts/python.exe`
(Python 3.12.13), rather than global Python 3.14.4.

Initial suite: 557 passed, one failed. After repairs: **562 passed**, 298 dependency
deprecation warnings, in 22.34 seconds. Logs: `baseline_unrestricted.log` and
`verified_test_run.log` in the repository root.

Controlled fixture results, before repairs:

| Input | Ingestion | Retrieval and answer result |
|---|---|---|
| Native text | Complete | Correct launch code retrieved and answered |
| Simple text-aligned table | Complete | Q2 value 1800 retrieved; answer omitted the value |
| Image-only scanned text | Failed | No chunks; expected code missing from retrieval |
| Mixed native text, table, scanned page | Complete | Scan silently omitted; officer name missing |

These are diagnostic fixtures created by the assistant, not the user's four PDFs.
The table fixture tests aligned text, not complex real-world tables. Charts,
photographs, handwriting, and arbitrary diagrams remain untested.

Evidence: `data/local_debug/probes/report.json`, `repair_verification.json`,
`local_pdf_probe.log`, and `local_debug_server.log`.

## Confirmed findings

| Priority | Finding | Evidence / disposition |
|---|---|---|
| High | No OCR or image interpretation | Scan extracted zero characters; mixed PDF completed with only two text chunks for three pages. Open. |
| High | Incorrect answers can receive high confidence | Orchid emergency-code question received unrelated Juniper launch-code answer, marked answered/high confidence. Open. |
| High | Table fact omitted from answer | Value was in retrieved evidence but fallback returned only the table caption. Open. |
| High | Answer-model authentication fails | Configured Groq endpoint returned HTTP 401 `invalid_api_key`; application falls back to extractive text. Open external configuration dependency. |
| High | Document listing disappears after restart | Four earlier registry entries disappeared while persistent index chunks remained searchable. Registry owner is the in-memory `_DOCS` dictionary in `backend/ingestion.py`. Open. |
| Medium | Source selector ignored | Frontend sent source; `AskRequest` discarded undeclared field. Fixed by declaring optional source; tested in all four retrieval modes and live HTTP/browser workflow. |
| Medium | PDF citation pages start at zero | V2 loader retained PyPDF zero-based metadata. Fixed at `PDFLoader`; fresh upload and browser show page 1. Existing indexed documents require reindexing. |
| Medium | Existing PDF test fixture malformed | Hand-written stream lengths/xref caused PyPDF MemoryError. Replaced with valid writer-generated multipage PDF and citation assertions. Fixed. |

Other observations: Chroma telemetry logs compatibility errors; these did not
prevent the tested search and ingestion operations. Optional embedding warmup
references `get_vector_store` without importing it in `backend/main.py`; this is
a code-inspection finding, not yet reproduced with warmup enabled.

## Phase 0 — Establish reproducible local baseline

Status: completed for initial diagnosis and the three repairs above.

Run the existing suite, start isolated storage, upload controlled PDFs, record
health/readiness and actual question responses, and verify the repaired source
selector and physical page citations in the browser. Preserve original data.

## Phase 1 — Audit the four supplied PDFs and freeze expected answers

Assistant actions:

- Render and inspect every page, recording text regions, tables, images, scans,
  page count, languages, rotation, encryption, and file size.
- Build page-level expected facts with source coordinates and expected values.
  Distinguish native text, text within images, table relationships, and visual
  information such as chart trends or diagram connections.
- Prepare at least 40 questions across the corpus, including text, table cells,
  numeric comparison, image content, cross-page evidence, and unanswerable cases.
- Test each file separately and together, using source filters to detect leakage.

Exit: a reviewed-by-assistant corpus manifest and answer set grounded in the
actual PDFs. No manual testing is assigned to the user.

## Phase 2 — Preserve mixed PDF content during ingestion

Assistant actions:

- Add layout-aware extraction and OCR at the PDF loader boundary. Handle rotated
  scans and low-text pages explicitly; keep original page assets for inspection.
- Extract tables with headers, rows, units, merged cells, and continuation context.
  Preserve cell relationships in the indexed representation.
- Add a vision-capable route for image meaning beyond OCR: charts, diagrams, and
  photographs need visual interpretation, not just character recognition.
- Preserve physical page, content type, region coordinates, and extraction method
  through normalization, chunking, dense index, sparse index, and citations.
- Report page-level extraction coverage and errors; never claim complete content
  ingestion merely because some pages yielded text.

Exit: every relevant region in the four PDFs is represented with auditable
provenance, or an explicit visible failure. Expected facts survive extraction.

## Phase 3 — Make storage and retrieval reliable

Assistant actions:

- Persist the document registry and job status; reconcile them with both indexes
  after restart and interrupted ingestion. Define recovery for queued jobs.
- Keep table and image context together during chunking and apply source filters
  consistently in dense, sparse, hybrid, and reranked searches.
- Check duplicate upload behavior, reindexing, deletion, partial index writes,
  restart persistence, and missing/deleted sources.
- Compare retrieval modes using the frozen expected evidence, including source,
  physical page, and text/table/image provenance.

Exit: all required direct-fact questions retrieve expected evidence in the top
five results; no source-filter leakage or deleted-source retrieval; document
listing and both indexes remain consistent after restart. Report multi-hop
retrieval separately, rather than concealing misses in an aggregate score.

## Phase 4 — Correct answers, model access, and abstention

Assistant actions:

- Establish a working answer model: valid provider configuration or a locally
  hosted model with suitable hardware. Current backend supports Groq/OpenRouter;
  fully offline model and vision integration require implementation.
- Expose degraded/provider-unavailable behavior in the response/UI so fallback
  output is distinguishable from successful model generation.
- Check that answers address the question as well as agree with cited text.
  A true but irrelevant sentence must not count as a correct grounded answer.
- Repair table answers, numerical precision, units, cross-page synthesis, and
  citations; calibrate confidence using incorrect and unanswerable examples.
- Test provider authentication errors, timeout, rate limit, open circuit breaker,
  and missing model access without claiming normal operation.

Exit: every required answer in the frozen set matches the checked source facts;
all citations point to supporting pages; no high-confidence wrong answers in the
acceptance set; unanswerable questions abstain. Report failures explicitly.

## Phase 5 — Browser and failure-path testing

Assistant actions:

- Upload the four actual files through the UI and compare with API behavior.
- Exercise file selection, upload/progress/status, retry, source selector, all
  retrieval modes, result limits, Enter/Shift+Enter, refresh, and deletion.
- Check visible image/table evidence and source-page navigation once implemented.
- Test empty/corrupt/encrypted PDFs, duplicates, oversize uploads, queue capacity,
  concurrent operations, restart, and offline/provider failure behavior.
- Check desktop and narrow layouts and actionable error messages.

Exit: each supported control and failure path has recorded executed evidence;
unsupported cases are explained accurately without silent content loss.

## Phase 6 — Final regression and handover

Assistant actions:

- Run the full automated suite and frozen real-PDF evaluations after final fixes.
- Start from a fresh isolated data directory, ingest all four files, ask the full
  question set, restart the server, and repeat retrieval and document checks.
- Record ingestion and query latency and memory use against measured hardware;
  document a repeatable local launch command and required model configuration.
- Deliver a final defect ledger with fixed/open items, reproducible evidence,
  exact acceptance results, and supported limitations.

Exit: phases 1–5 meet their criteria with no unresolved high-priority defects.
Passing the current 562 tests does not imply this phase is complete.

## Inputs needed next

Five representative PDFs have now been supplied and uploaded locally. The
assistant is recording their extraction and question-test evidence in the linked
corpus report; no manual testing is assigned to the user.

A working generation configuration is also needed for model-based acceptance:
configure a valid key locally without posting it in chat, or choose fully local
inference so the assistant can assess hardware and implement that route.
