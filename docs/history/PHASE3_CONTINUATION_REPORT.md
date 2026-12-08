# Phase Three continuation report

Date: 1 December 2026.

The continued local inference fixes are implemented and tested. All requested development values/entities now match, but **strict claim-grounding acceptance is still open**. This is not a claim of perfect answers or showcase readiness.

## Executed verification

| Check | Source-filtered | Combined corpus |
|---|---:|---:|
| Requested answer values/entities matching frozen checks | 50/50 | 50/50 |
| Correct abstention on missing information | 10/10 | 10/10 |
| Visual values/entities matching checks | 9/9 | 9/9 |
| False refusals | 0 | 0 |
| Inference failures | 0 | 0 |

These are development-set content checks, not exhaustive semantic-grounding scores. A response can contain the required answer and still add an unsupported claim or cite incomplete evidence. Those defects remain below; the strict frozen rubric is not marked passed.

- Final full software regression: **680 passed**, 298 warnings. Focused local-inference tests: **67 passed**.
- **120 real PDF requests** executed and manually reviewed against the frozen 60 development questions, separately and together. No answers or page IDs were embedded as backend special cases.
- **7/7 independent local-model controls passed:** text lookup, missing information, graph reading, a printed fraction, exact arithmetic, a different LCM input set, and refusing to follow an instruction embedded in source text.
- A final units-only postprocessing repair was tested with **four real API requests**, covering distance and time in both scopes, and the complete 680-test software suite afterward. The full 120-request source snapshot and the final units-patch source snapshot are retained separately. Bulk response files were not rewritten to impersonate final-patch executions.
- All **34 unique source-image URLs** used in the PDF runs returned valid PNGs whose SHA-256 hashes matched the exact model inputs.
- Actual model outage returned an explicit inference failure. Restart restored a correct Lotus table answer and all five persisted documents/745 chunks. No silent fallback was used.
- All five original PDF hashes still match their ingestion manifests. Previous Phase One, Two and Three seals remain intact.
- The **40 held-out questions remain unexecuted**; their labels were not used for these repairs.

## Root causes repaired

1. Visual enrichment replaced retrieved table rows with introductory page prose, then discarded other chunks from that page. It now promotes existing evidence while preserving distinct rows. Lotus answers cite the chart on physical page 11.
2. Figure-number matching confused decimal measurements such as 7.2 m with a figure caption. It now recognizes explicit figure references or numbered caption lines. The correct distance diagram is retrieved across the combined corpus.
3. Construction questions were omitted from visual routing. They now recover the actual triangle example instead of using exercise numbers as side lengths.
4. A joint-graph request could select an individual-series crop because its OCR contained the year. Combined graph selection was repaired. Small animal images are passed as original raster crops rather than being buried in a full-page render.
5. Noisy page-wide OCR and an overly complex output schema caused wrong graph readings. Direct visual questions now use a small image-reading schema and the selected original image. Citations are assigned to the actual attached image contexts and this mechanical assignment is disclosed in response metadata; it is not a semantic verification verdict.
6. A rotated diagram label was read as X1 instead of 11. Diagram reading now receives the native labels from that exact crop, without unrelated page text. Graphs remain isolated from misleading OCR scale text.
7. Symbolic formulas were routed into the numeric interpreter, inferred prime factors failed source validation, and power-value requests sometimes repeated the expression. Transcription and computation now have separate output constraints. Explicit GCD/LCM and power requests use their original inputs, with the existing source-operand guard retained.
8. Computation discarded requested explanations and units. Explanations are preserved with a bounded field; an unbounded explanation-loop regression was reproduced and corrected. A computed result retains an unambiguous unit explicitly printed with that cited result. Conflicting source units are recorded as ambiguous rather than guessed.
9. Machine-only abstention flags are converted to a readable missing-evidence message without promoting a refusal into an answer.

All intermediate unsuccessful attempts are retained under the revision artifact directory. New regression tests use different numbers, figure labels and triangle names where practical, rather than embedding this corpus's expected answers.

## Grounding defects still open

- **s04:** the requested leafless explanation is correct, but the response adds a chlorophyll claim not explicitly supported by the cited statement.
- **d52:** the common waxy adaptation is correct, but the citation does not cover both lotus and duck feathers.
- **d54:** the genus/species answer needs both the naming rule and the table entry cited.
- **d55:** computed value and intended classification are present, but premise/quotation citations need exact checking. Frozen wording is ambiguous: 625 is also 25 squared, while the intended classification concerns exponent 4.
- **Combined i03/i04:** the correct definitions are accompanied by an unnecessarily broad citation set.

These are genuine outstanding acceptance items. Required-answer matching must not be advertised as full grounded-answer accuracy. Confidence and semantic-grounding scores remain absent; citations remain unverified. The next work is claim-level support checking, removing unsupported additions, and selecting sufficient, relevant citations, followed by held-out acceptance and remaining browser/failure-path tests.

## Runtime and scope

The same project-private Ollama/Qwen3-VL 4B local runtime is used; document-bearing requests remain on loopback. The five PDFs, original extraction assets and indexes were reused. No user testing is required. OneDrive was left running during this continuation.

The app runs at [localhost:9829](http://127.0.0.1:9829). The launch commands remain `.venv\Scripts\python.exe evals/pdf_phase3/model_runtime.py start` and `.venv\Scripts\python.exe evals/pdf_phase3/serve.py` for this existing installation.

Observed bulk-run median request times were 1.734 seconds filtered and 1.679 seconds combined. These are descriptive development measurements, not an isolated load test.

## Evidence

- [Filtered responses](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/filtered_hybrid.json>)
- [Combined responses](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/combined_hybrid.json>)
- [120 manual content reviews and grounding notes](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/semantic_review.json>)
- [Comparison metrics](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/comparison.json>)
- [Final units API rechecks](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/unit_patch_checks.json>)
- [Independent real-model controls](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/real_model_controls.json>)
- [Actual outage and recovery](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/runtime_recovery.json>)
- [Bulk source hashes](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/source_hashes.json>)
- [Final source hashes](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/final_source_hashes.json>)
- [PDF integrity](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/corpus_integrity.json>)

- [Source image delivery audit](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/asset_delivery.json>)
- [Final app health](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3_revision/final_health.json>)
