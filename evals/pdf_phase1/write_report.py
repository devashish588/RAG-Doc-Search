"""Render the measured Phase 1 completion report without altering application code."""
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
OUT=ROOT/'data/local_debug/phase1'


def main():
    metrics=json.loads((OUT/'metrics.json').read_text())
    manifest=json.loads((OUT/'corpus_manifest.json').read_text(encoding='utf-8'))
    ingestion=json.loads((OUT/'ingestion_with_event_timings.json').read_text(encoding='utf-8'))
    environment=json.loads((OUT/'environment.json').read_text())
    filtered=metrics['filtered_hybrid'];combined=metrics['combined_hybrid']
    lines=['# Phase 1 — PDF RAG evaluation and baseline report','',
           '**Date:** 30 November 2026. **Status:** Phase 1 completed; the application is not showcase-ready.','',
           'Phase 1 established checked ground truth, an immutable development/held-out split, a fresh local baseline and a reproduction-ready failure ledger. Production application behavior was not changed in this phase.','',
           '## Main finding','',
           'The main accuracy failure is that source-faithful excerpts are treated as answers even when they do not answer the question. Visual understanding and complex mathematical extraction are also incomplete. High page retrieval and valid citations therefore coexist with poor answer correctness.','',
           '| Reviewed hybrid result | Source filtered | Combined corpus |',
           '|---|---:|---:|',
           f"| Fully correct answerable cases | {filtered['answerable_fully_correct']}/50 (50%) | {combined['answerable_fully_correct']}/50 (48%) |",
           '| Partially correct answerable cases, not counted as full credit | 3/50 | 3/50 |',
           '| All nominated supporting pages retrieved at five results | 48/50 (96%) | 45/50 (90%) |',
           '| Correct refusals on unanswerable cases | 8/10 (80%) | 6/10 (60%) |',
           '| High-confidence incorrect answered responses | 15 | 17 |',
           '| Incorrect refusals of answerable questions | 9/50 | 10/50 |',
           '| Invalid inline citation indexes | 0 | 0 |',
           '| Unresolvable structured source/page citations | 0 | 0 |','',
           'Correctness was reviewed against source renders and explicit required facts. It is not a keyword-hit score. Page coverage is a coarse nominated-page diagnostic, not proof that a required table cell or visual relationship reached the context. Partial answers remain separate.','',
           '## What was executed','',
           '- Audited all five original PDFs: 188 physical pages. All original file hashes remained unchanged.',
           '- Inspected every page at contact-sheet scale for layout/content classification; inspected all 38 physical pages used by gold evidence at readable resolution.',
           '- Created and froze 100 source-checked cases: 60 development and 40 held out.',
           '- Found 39 duplicate-page groups; supporting-page clusters do not overlap development and held-out splits.',
           '- Uploaded all five files to fresh isolated storage, recorded extraction coverage, processing events, sampled memory and final readiness.',
           '- Executed 300 development question requests: 60 in each of four retrieval modes, then 60 combined-corpus hybrid requests. All returned HTTP 200.',
           '- Source-reviewed all 120 hybrid responses for correctness and grounding. Other modes were compared on retrieval/contracts; no semantic-accuracy claim is made for those modes.',
           '- Kept all 40 held-out questions unexecuted and out of RAG prompts; the runner loads only development.json.',
           '- Ran the existing software suite with external provider keys disabled: **568 passed, 5 skipped, 298 warnings, 22.81 seconds**. The five skipped tests are provider-dependent tests gated on an LLM key.','',
           'No external answer or vision model was used. The baseline health endpoint advertised `answer_model: null`; answer modes were extractive or abstained. This measures the current local fallback pipeline, not the potential quality of an unconfigured generative model.','',
           '## Corpus and fresh ingestion','',
           '| Document | Pages | Chunks | OCR pages | Detected ruled tables | Server-event processing seconds |',
           '|---|---:|---:|---:|---:|---:|']
    for original,run in zip(manifest,ingestion['documents']):
        state=run['document'];summary=state['extraction_summary']
        lines.append(f"| {original['filename']} | {original['page_count']} | {state['chunks_indexed']} | {summary['ocr_pages']} | {summary['table_count']} | {run['server_event_processing_seconds']} |")
    lines += ['',
              '**Totals:** 188 pages, 554 indexed chunks, OCR on 24 pages and 97 detected tables. Both Chroma and BM25 reported 554 chunks and readiness was healthy. All pages yielded some text; this does not prove every word, cell, formula or image was extracted correctly.',
              '',
              'This is a new baseline on the frozen current code. Earlier reports used 548 chunks before the latest table-cell geometry change was re-ingested; those runs are historical comparisons and are not silently reused here.',
              '',
              'The native-text audit found 20 pages with fewer than 40 characters. The runtime OCR route processed 24 pages because its layout-normalized text representation differs from the audit representation. These are different metrics, not interchangeable scan-page counts.',
              '',
              f"Observed server resident-memory peak sampled every five seconds was **{ingestion['sampled_peak_server_rss_mb']} MB**. This is a sampled lower bound on peak memory, not a full process-tree maximum. The machine reports {environment['logical_cpus']} logical CPUs and {environment['memory_total_gb']} GB RAM.",
              '',
              'Ingestion monitoring encountered two connection disconnects. The first aborted the initial monitor; a resumed monitor recorded another and continued. All uploads eventually completed. Logs show continued ingestion; this is not evidence of a server crash. The disconnect cause remains unisolated. Poll-based queue-inclusive times are observation times; the table uses server event durations.',
              '',
              '### Document characteristics','',
              'The books are predominantly English. Devanagari front matter/labels occur in the science/mathematics books; the passbook example contains multilingual headings. Mathematical symbols and private-use font glyphs require special handling. No handwriting benchmark was constructed.']
    encrypted=[d['filename'] for d in manifest if d['encrypted']]
    rotated=[p['page_id'] for d in manifest for p in d['pages'] if p['rotation']]
    lines += [f"Encrypted files observed: {len(encrypted)}. Pages carrying a nonzero PDF rotation flag: {len(rotated)}.",
              '',
              'A raster image or vector drawing is not automatically a meaningful diagram: decorative borders also trigger the runtime visual-coverage flag. The audit retains raster/vector/table/superscript counts per page rather than calling all such pages understood.',
              '',
              '## Dataset and protection against leakage','',
              '| Category | Development | Held out | Total |','|---|---:|---:|---:|']
    dev=json.loads((HERE/'development.json').read_text(encoding='utf-8'))
    held=json.loads((HERE/'held_out.json').read_text(encoding='utf-8'))
    for kind in ['text','table','math','visual','multi_passage','unanswerable']:
        a=sum(c['category']==kind for c in dev);b=sum(c['category']==kind for c in held)
        lines.append(f'| {kind} | {a} | {b} | {a+b} |')
    lines += ['',
              'Each case has a stable ID, document scope, expected answer, acceptable-equivalence policy, required facts, difficulty, evidence page/printed label/normalized region, grading rules and likely failure class. Unanswerable cases have scoped missing-fact rationales instead of invented supporting evidence. Derived numerical gold values were independently checked using exact arithmetic.',
              '',
              'All previously exercised 40 diagnostic questions remain development cases. The mathematics mini book shares its first 20 pages and later answer/back-matter pages with the full book; all 12 performance-checker pages are excerpts of the full book. Duplicate copies are accepted as equivalent evidence in combined-corpus evaluation.',
              '',
              'The split is frozen with SHA-256 hashes. Authoring/verification of held-out gold is not an application evaluation. Held-out source facts are naturally present in the indexed PDFs, as required for RAG; held-out question/answer labels are not indexed or sent in prompts. Page-family separation is a bounded overlap check, not a proof that every paraphrase or repeated answer-key fact has been discovered.',
              '',
              '## Retrieval comparison','',
              'Settings were fixed at five dense candidates, five sparse candidates, five fused results and five final reranked results, as applicable. They were not tuned during this phase. Latencies are serial local HTTP observations after ingestion; p95 uses the nearest-rank definition.',
              '',
              '| Run | All nominated pages found | HTTP success | Median seconds | p95 seconds |',
              '|---|---:|---:|---:|---:|']
    for name,m in metrics.items():
        lines.append(f"| {name} | {m['all_nominated_pages_retrieved']}/50 | {m['http_statuses'].get('200',0)}/60 | {m['latency_median_seconds']} | {m['latency_p95_seconds']} |")
    lines += ['',
              'Filtered runs had zero returned-source leakage. All inline citation indexes stayed in bounds, and structured citations resolved to real sources and valid physical pages. The reranker returned five reranked passages for all 60 reranked requests and reported `reranker_status: ok`; a successful ranking call is not proof of improved answer quality.',
              '',
              'The combined corpus had exact duplicate passage text in two of its 60 contexts. One geometry question that was correct with a source filter became incorrect when all files were searched. This is evidence for investigating source/entity binding and context selection; it does not isolate the full ranking root cause.',
              '',
              '## Per-category reviewed correctness','',
              '| Category | Source filtered: full / partial / incorrect | Combined: full / partial / incorrect |',
              '|---|---:|---:|']
    for kind in filtered['by_category']:
        a=filtered['by_category'][kind];b=combined['by_category'][kind]
        lines.append(f"| {kind} ({a['cases']} cases) | {a.get('correct',0)} / {a.get('partial',0)} / {a.get('incorrect',0)} | {b.get('correct',0)} / {b.get('partial',0)} / {b.get('incorrect',0)} |")
    lines += ['',
              'Visual cases include six graph-value questions, two route-diagram questions and one image-identification question. **None of the nine development visual cases received a correct answer.** Multi-passage cases had only one fully correct answer out of four.',
              '',
              '## Grounding: why valid citations did not imply correct answers','',
              'The assistant reviewed original-PDF support separately from question relevance. Review units are sentences and table-field assertions, with structural instructions excluded and malformed fragments marked unassessable. Compound mathematical strings remain a limitation of this unit segmentation; this is not a complete logical-atom annotation benchmark.',
              '',
              '- Filtered hybrid: 110 reviewed assertion units were source-supported; 10 fragments were not assessable; 7 non-factual instructions were excluded.',
              '- Combined hybrid: 111 supported units; 10 unassessable fragments; 9 excluded instructions.',
              '- Every emitted review unit also matched text in its actual inline-cited retrieved context (127/127 filtered; 130/130 combined). This is transcription fidelity, not semantic answer correctness.',
              '',
              'Do not report these copy-heavy results as “100% grounded QA.” Fungi can be described accurately with a valid citation while still being the wrong answer to a question about dodder. Ten unassessable units per run also prevent claiming complete mathematical grounding.',
              '',
              '### Concrete reproduced failures','',
              '| Case | Requested answer | Observed behavior | Confidence |',
              '|---|---|---|---:|',
              '| s04 | Why dodder cannot photosynthesise: it is leafless | Returns “Fungi do not have chlorophyll…” | 97.06% |',
              '| s06 | Charles Darwin | Repeats “This is called the theory of survival of the fittest” | 95.56% |',
              '| d49 | HCF of 15,45,105 = 15 | Repeats the exercise question without the HCF | 96.14% |',
              '| i06 | Table fraction 81/2401 | Source fraction becomes adjacent numbers; answer refuses | Not a correct answer |',
              '| b05 | Vijay’s 2012 wheat production = 55 quintals | Returns graph introduction/questions, no value | High |',
              '| w08 | Telephone number absent; should refuse | Returns Ranjit journey facts | 89.11% |',
              '| d60 | Motorbike brand/model absent; should refuse | Returns unfinished “Sachin and Sameer started on a” | 82.50% |','',
              '## Prioritized failure ledger','',
              'There are **57 failing/partial response entries across the 120 reviewed requests**, not 57 independent root defects. Every entry includes its question, expected/actual answer, confidence, source coordinates or missing-fact rationale, observed stage, owner to investigate and recommended phase.',
              '',
              '| Priority | Finding | Evidence and next owner |',
              '|---|---|---|',
              '| High | Visual semantics unavailable | 0/9 correct; extraction records no visual interpretation. Phase 2 assets/regions, Phase 3 vision inference. |',
              '| High | Question relevance/entity binding absent in fallback | s04, s06, d49 and d50. `_extractive_answer` uses term overlap; Phase 3 generation and Phase 5 answer verification. |',
              '| High | Confidence rewards evidence copying | 15/17 high-confidence incorrect responses. `ConfidenceEstimator.estimate` combines retrieval and grounding without an explicit question-correctness signal; Phase 6. |',
              '| High | Fractions/table row relationships incomplete | i06, d45, d46. Inspect PDF extraction and context selection separately; Phase 2 and Phase 4. |',
              '| High | Incomplete multi-passage synthesis | d52, d54, d55. Retrieve and combine required premises; Phase 4/5. |',
              '| High | Missing-information questions receive related excerpts | w08, d60, combined d56/d58; Phase 6 answerability/refusal. |',
              '| High | Combined-corpus distractors change answers | m05 changes from correct to incorrect; exact ranking cause unisolated; Phase 4. |',
              '| Medium | Ingestion polling disconnects | Two observed connection drops, eventual completion. Cause unisolated; Phase 7. |',
              '| Low | Non-fatal telemetry compatibility errors | Chroma logs `capture() takes 1 positional argument but 3 were given`; tested indexing/querying still work; Phase 7. |','',
              'Code inspection and reproductions identify mechanisms and likely owners; they do not establish that every defect has a fully isolated root cause. No repair was applied during this phase.',
              '',
              '## Completion gates','',
              '| Phase 1 requirement | Outcome |','|---|---|',
              '| Checked corpus manifest and stable IDs/hashes | Complete |',
              '| 100 verified cases with expected answers and source regions | Complete; source review on 38 referenced pages, exact arithmetic checks |',
              '| 60 development / 40 held-out split frozen before new runs | Complete; no supporting-page cluster overlap |',
              '| Held-out labels excluded from RAG evaluation/tuning | Complete; zero held-out requests |',
              '| Fresh ingestion and all development cases executed | Complete; five uploads, 300 requests |',
              '| Semantic correctness separated from page/term matching | Complete; 120 hybrid responses reviewed |',
              '| Grounding/citations/confidence assessed separately | Complete with explicit assertion-segmentation/reviewer limitations |',
              '| Failure ledger and Phase 2 handover | Complete |',
              '| Production source and original PDFs unchanged | Verified by SHA-256 comparison |','',
              '### Limits of this baseline','',
              '- Source-based semantic review was performed by one assistant; it is not independently human-adjudicated. Borderline cases have explicit rationales, including i01, d48, d53 and b07.',
              '- The development set is small and intentionally contains historical failures. These percentages are not estimates for arbitrary unseen PDFs.',
              '- Dense/sparse/reranked answer bodies were executed but not fully semantically graded; only hybrid accuracy is reported.',
              '- All external generation was disabled. Five provider-dependent software tests were skipped; no new provider-authentication or remote-model-quality claim is made.',
              '- The source audit is exhaustive structurally and at contact-sheet scale, not a word-by-word OCR transcription of all 188 pages.',
              '- Existing software tests passing does not mean the acceptance quality targets have been met.',
              '',
              '## Phase 2 handover','',
              '1. Use the frozen development cases; do not tune on held-out questions.',
              '2. Repair fraction/root/bracket representation, starting with i06 and the Practice Set 26 table. Preserve row/column identity and blank exercise cells.',
              '3. Audit text inside image regions even when a page already has more than 40 native characters. Record extraction coverage per region.',
              '4. Preserve chart/diagram regions, axes, legends and coordinates for the later vision route. Extracting labels must not be claimed as understanding bar heights.',
              '5. Add extraction-specific checks against the checked source regions and repeat development evaluation into a new run directory. Keep this baseline sealed.',
              '6. Continue to Phase 3 working text/vision inference, then relevance/claim verification and confidence calibration. Threshold changes alone will not solve the observed failures.',
              '',
              '## Artifacts and reproduction','',
              '- [Development cases](../evals/pdf_phase1/development.json)',
              '- [Held-out cases — keep out of tuning](../evals/pdf_phase1/held_out.json)',
              '- [Frozen split and hashes](../evals/pdf_phase1/freeze.json)',
              '- [Grading protocol](../evals/pdf_phase1/RUBRIC.md)',
              '- [Corpus manifest and per-page audit](../data/local_debug/phase1/corpus_manifest.json)',
              '- [Duplicate-page groups](../data/local_debug/phase1/duplicate_pages.json)',
              '- [Measured metrics](../data/local_debug/phase1/metrics.json)',
              '- [Filtered semantic/claim reviews](../data/local_debug/phase1/filtered_hybrid_review.json)',
              '- [Combined semantic/claim reviews](../data/local_debug/phase1/combined_hybrid_review.json)',
              '- [Failure ledger](../data/local_debug/phase1/FAILURE_LEDGER.md)',
              '- [Full failure reproductions](../data/local_debug/phase1/failure_ledger.json)',
              '- [Ingestion and event timings](../data/local_debug/phase1/ingestion_with_event_timings.json)',
              '- [Environment and dependency versions](../data/local_debug/phase1/environment.json)',
              '',
              'Raw response files, ten source-evidence sheets and ten all-page contact sheets are retained under `data/local_debug/phase1/`. Original PDFs were not changed or committed. The baseline is sealed against accidental result/dataset overwrite.',
              '',
              'To validate the existing evidence:',
              '```powershell',
              '.venv\\Scripts\\python.exe evals/pdf_phase1/validate.py',
              '```','',
              'To repeat a development-only evaluation, start the isolated local-only server from the project root, then use a second shell. Use a new run tag to preserve the sealed baseline:',
              '```powershell',
              '$env:PYTHONPATH = (Get-Location).Path',
              '.venv\\Scripts\\python.exe evals/pdf_phase1/serve.py',
              '# In a second shell:',
              '.venv\\Scripts\\python.exe evals/pdf_phase1/run.py evaluate --mode dense,sparse,hybrid,hybrid_rerank --scope filtered --run-tag repeat_01',
              '.venv\\Scripts\\python.exe evals/pdf_phase1/run.py evaluate --mode hybrid --scope combined --run-tag repeat_01',
              '```','',
              'The server binds to localhost:9827, reuses persisted Phase 1 uploads/indexes and starts with all remote LLM keys empty. The runner refuses an advertised answer model. The temporary Phase 1 server was stopped after measurement to release memory; its evidence and indexes remain available for reproduction. No manual testing by the user is required.']
    (ROOT/'docs/PHASE1_EVALUATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Wrote docs/PHASE1_EVALUATION_REPORT.md')


if __name__=='__main__':
    main()
