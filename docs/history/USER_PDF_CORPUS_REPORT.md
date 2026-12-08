# Five-PDF local debugging report

Date: 30 November 2026. Scope: the five files supplied from the MiTaWa directory.

## Corpus

| PDF | Physical pages | Initial low-text pages (<40 characters) |
|---|---:|---:|
| General Science Mini Book | 21 | 6 |
| Mathematics Mini Book | 27 | 7 |
| Mathematics Performace Checker | 12 | 0 |
| Mathematics | 116 | 7 |
| worst cases, 7th science | 12 | 0 |
| Total | 188 | 20 |

Initial ingestion completed for all five files: 40, 38, 19, 212 and 30 chunks,
respectively (339 total). Completion did not establish complete content coverage.
The original files were read without modification; all indexes and generated
assets are under the ignored `data/local_debug/` directory.

After the extraction repairs, re-ingestion completed with 69, 57, 41, 335 and
46 chunks (548 total). All 188 pages produced text; OCR ran on 24 pages and 97
ruled tables were detected. Those counts describe extraction coverage, not OCR
accuracy, table correctness or visual understanding. The re-ingestion queue
finished in about 458 seconds on this machine, including waiting behind earlier
files. Restart verification restored all five completed document records, and
readiness reported 548 chunks in each index.

Structural audit covers every page. Visual verification so far covers selected
table, formula, diagram and graph pages, rather than a claim of exhaustive visual
inspection. A 40-question diagnostic set is in `evals/user_pdf_questions.json`.

## Baseline question results

All 40 HTTP requests succeeded. For 35 answerable questions:

- 33 retrieved the expected physical page in the displayed top-five hybrid results.
- 33 retrieved the expected terms somewhere in the evidence.
- Only 9 answers contained all expected terms.
- Two of five unanswerable questions abstained; three returned an answer.
- No returned chunk crossed the selected source filter.

These term checks screen failures. They are not semantic answer-accuracy scores:
an expected number may appear in an unrelated paragraph or axis tick.

Graph ground truth was read visually on physical page 61 of Mathematics:
Ajay/Vijay production for 2011 is 40/40, 2012 is 50/55, 2013 is 40/30,
and 2014 is 45/40 quintals. Reading axis labels without bar heights is insufficient.

## Latest executed comparison

The final code passed **573 automated tests**, with 298 dependency warnings, in
24.37 seconds. `git diff --check` reported no whitespace errors. The unchanged
40-question set was repeated against the repaired, restarted, local-only app:

| Diagnostic | Baseline | Current |
|---|---:|---:|
| Successful HTTP requests | 40/40 | 40/40 |
| Expected physical page in top five (answerable questions) | 33/35 | 34/35 |
| Expected terms in retrieved context | 33/35 | 34/35 |
| Expected terms in answer | 9/35 | 20/35 |
| Abstention on unanswerable questions | 2/5 | 4/5 |
| Source leakage | 0 | 0 |

These are screening metrics, not proof of semantic correctness. All six visual
wheat-graph questions still fail the answer-term screen. The latest browser
counterexample asks for the second power with top-k=3 and gets a sentence about
the first power, marked high confidence. This directly demonstrates that the
project is **not fully working** despite its green automated suite.

Live smoke tests for dense, sparse, hybrid and reranked modes each returned HTTP
200, three chunks for requested top-k=3, positive page numbers, source filtering,
and citation indexes within the returned context. This validates the tested
contracts, not broad retrieval accuracy across each mode.

## Repairs implemented

1. Layout extraction retains native superscript spans, for example `5^(4)`.
2. Local OCR reads pages with insufficient native text. Regression testing recovers
   the synthetic scan's `ORC-917`; real PDF coverage is recorded per page.
3. Ruled table rows carry explicit column labels and `[blank]` markers. Original
   page text and page renders remain available for checking merged cells/fractions.
4. PDF assets and manifests record page provenance, extraction method, table count,
   and OCR use. Visual interpretation remains explicitly unavailable; OCR does
   not establish understanding of graphs, pictures, or diagram connectivity.
5. The document registry is written atomically and restored at startup. Jobs found
   interrupted are marked failed with a retry message. Completed-job restart and
   deletion persistence have automated regression coverage.
6. Extractive fallback preserves wrapped sentences and their negations. Citations
   retain original context indexes rather than selection-order indexes.
7. API output reports generated/extractive/context-only mode. The frontend warns
   when it is displaying extracted text without an answer model.
8. Ingestion announces extraction/processing before slow PDF/OCR work starts.
9. Optional embedding warmup now imports the vector-store function it calls.
10. Incremental BM25 rebuilds retain physical pages and extraction provenance,
    including table-row metadata; sparse data was rebuilt from authoritative
    Chroma records and verified after restart.
11. Explicit V1 answer context is no longer expanded with hidden adjacent chunks.
    Returned passages, citation numbering and requested result limits stay aligned.
12. Frontend assets have modification-based version URLs, so open browser tabs
    receive repaired controls/notices after reload. Hybrid Top results now uses
    the selected limit instead of doubling it.

The earlier source-filter and one-based PDF page fixes remain in place.

## Local-only testing boundary

Automatic approval review rejected the first real-PDF question run because the
configured Groq client could transmit PDF excerpts without destination-specific
authorization. No approved corpus question run used that path. The server was
restarted with no answer-model keys, and `/health` returned `answer_model: null`.
The evaluation script refuses to run if `/health` advertises an answer model.

Earlier synthetic-data testing established HTTP 401 `invalid_api_key` at Groq.
No credential was printed or changed. Local embedding/OCR model assets may be
downloaded, but local-only corpus tests do not send PDF excerpts for generation.

## Remaining acceptance gaps

- No working generative answer model is running. Locally retrieved excerpts are
  not a substitute for reliable reasoning or synthesis.
- Graph heights, image meaning, diagram connectivity, nested fractions, and some
  merged/multilevel table headers require further extraction/vision work.
- Answer confidence currently measures evidence support; it does not establish
  that the answer addresses the question. False-answer/abstention tests still
  need repair and semantic review after a model route is chosen.
- OCR on partial-text pages with more than 40 native characters is not yet a
  complete region-by-region extraction strategy. Language-specific OCR accuracy
  and advanced mathematics have not been established.
- Recovery from interrupted partial index writes needs transactional/reconciliation
  testing; durable status alone does not make both indexes transactional.
- Browser upload/retry/delete and adverse-input coverage remain to be completed.
- Memory and latency budgets for the new extraction/OCR dependencies still need
  measurement against the intended deployment hardware.

## Revised phases

| Phase | Work | Status |
|---|---|---|
| 0 | Local baseline and controlled fixtures | Executed |
| 1 | Five-file page audit and source-checked question set | Structural audit and 40-question baseline executed; visual audit partial |
| 2 | OCR, layout, tables, maths notation, image coverage | First implementation; advanced visual interpretation open |
| 3 | Retrieval and durable lifecycle | Source filter and registry repaired; broader crash/index checks open |
| 4 | Generation, relevance, confidence and abstention | Model route required; remaining failures documented |
| 5 | Complete browser and failure-path tests | Partial |
| 6 | Fresh full-corpus acceptance and final regression | Pending preceding criteria |

## Reproduce diagnostics

Use the project Python 3.12 virtual environment. Current requirements pin the
additional local extraction dependencies. Run:

```powershell
.venv\Scripts\python.exe evals/audit_user_pdfs.py
.venv\Scripts\python.exe evals/ingest_user_corpus.py --label ingestion
.venv\Scripts\python.exe evals/evaluate_user_corpus.py --label baseline
.venv\Scripts\python.exe -m pytest tests -q
```

The first two scripts target the exact supplied source paths; the evaluator uses
localhost:9826 and requires remote generation disabled. Do not run ingestion
repeatedly against a corpus whose previous copies are still indexed when comparing
metrics. Use a fresh DATA_DIR and the shared FastEmbed cache.

Detailed evidence is in `data/local_debug/user_corpus/`: `manifest.json`, page JSON
files, `ingestion.json`, `repaired_ingestion.json`, `restart_verification.json`,
`current_hybrid_results.json`, `current_hybrid_summary.json`, and
`all_modes_verification.json`. The full-suite log is `user_corpus_regression.log`.

Implementation references: [PyMuPDF page extraction/table APIs](https://pymupdf.readthedocs.io/en/latest/page.html)
and [RapidOCR Python interface](https://github.com/RapidAI/RapidOCRDocs/blob/main/docs/quickstart.en.md).
