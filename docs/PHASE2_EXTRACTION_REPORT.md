# Phase Two — extraction and evidence preservation report

Date: 30 November 2026. Phase Two implementation and local verification completed within the boundaries below. Later-phase answer quality work remains.

## Delivered

- Native fraction bars are reconstructed inside confirmed table cells, including `81/2401` and adjacent `3/7` factors. Outside cells, native math layout remains unchanged and potential math layouts are flagged for visual review. No exercise answers are filled in.
- Superscript runs, ordinary brackets and signs are retained. Text-trace Unicode recovers available characters that ordinary extraction returns as replacement glyphs. Unresolved private-font components remain flagged, with raw text and renders preserved.
- Table evidence retains headers, row/column slots, cell bounds, raw and normalized values, real blank cells, and recognized merged-cell anchors. Table row chunks retain identity and evidence metadata.
- Mixed pages receive image-region OCR even when native text exceeds 40 characters. OCR lines retain boxes, scores, duplicate/low-confidence decisions, and explicit error/skip reasons. Accepted text is indexed as coherent regions.
- Every page has a render and evidence sidecar. Raster regions, vector clusters and ruled tables have crops. Their types describe geometry, not visual understanding.
- Version 2 evidence survives chunking and dense/sparse retrieval. Registered-document API routes reopen evidence and allowlisted PNG assets.

## Test results

- Full final-code regression run: **608 passed, 5 skipped, 298 warnings, 45.24 seconds**. The five skips require external provider keys. No external answer or vision model was used.
- **40 added parameterized regression cases**, plus 3 existing PDF extraction regressions: **43 focused checks passed** as part of the full suite.
- Covered fractions (numeric, algebraic and signed), non-fraction stacked text, wide table rules, prose header rules, graph axes/year labels, unaligned operands, unstructured numeric-layout preservation, superscript fraction operands, multi-digit exponents, mixed raster/native pages and cropped pages at 0/90/180/270 degrees, physical page identity, blank pages, encrypted/corrupt files, OCR failure/empty/malformed output, duplicate suppression, low-confidence retention, table detection failure, merged rows/columns, real blank cells and fully blank rows, all three chunkers, long rows, repeat extraction, evidence APIs and inaccessible assets.
- Uploaded/re-ingested all five original PDFs; verified **188 pages** and **1868 PNG assets** by reopening them. Verified 19 asset responses through the registered-document API.
- Executed **300 development requests** with **0 held-out requests**. All five runs contain the same frozen 60 development cases.
- Verified provenance on **1483 returned chunks**. All requests returned HTTP 200; citation indexes were in bounds and source-filtered requests had no source leakage. Failed answer statuses: 0.
- Unresolvable structured source/page citations: 0. This verifies references, not that cited claims answer the question.
- Checked final server source hashes, all original PDF hashes against Phase One, and every sealed Phase One artifact. The earlier baseline and held-out dataset were preserved.
- Restart persistence smoke: 10 additional development requests (five before/five after restart), five persisted document records and their evidence PNGs reopened. Identical retrieved chunk ordering on 5/5 cases; identical answer bodies on 5/5.

## Fresh corpus results

| PDF | Pages | Indexed chunks | OCR regions completed | OCR failures | Tables | Blank cells | Unresolved glyph pages |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7th class General Science Mini Book.pdf | 21 | 82 | 85 | 0 | 7 | 18 | 0 |
| 7th class Mathematics Mini Book.pdf | 27 | 88 | 114 | 0 | 14 | 19 | 5 |
| 7th class Mathematics Performace Checker.pdf | 12 | 58 | 97 | 0 | 8 | 14 | 6 |
| 7th class Mathematics.pdf | 116 | 457 | 782 | 0 | 63 | 165 | 17 |
| worst cases, 7th science.pdf | 12 | 60 | 102 | 0 | 5 | 18 | 0 |

Pages yielding some searchable text: **188/188**. This is not a word-by-word transcription-accuracy claim.

Coverage totals: 1583 saved region candidates; 1180 completed OCR regions; 403 explicitly skipped regions; 0 failed OCR regions; 1205 accepted OCR lines; 1120 native-duplicate lines suppressed; 102 low-confidence lines retained only in evidence; 99 recognized merged slots. Extraction warnings: 0.

OCR-region counts differ from the Phase One OCR-page metric. More chunks or detected lines do not establish better answer accuracy. Some OCR results were reused from intermediate attempts by rendered-image hash; final ingestion timings are not cold-start benchmarks.

## Verified source repairs

The Practice Set 26 table was compared with its actual rendered source and the saved table crop. Assertions passed for both physical page 2 of the Performance Checker and its duplicate on full mathematics page 54:

| Source item | Phase One representation | Phase Two representation |
|---|---|---|
| Row iv, Value | `81 2401` | `81/2401` |
| Row iv, multiplication | Lost fraction structure and missing symbol extraction | `3/7×3/7×3/7×3/7` |
| Row i, indices | Superscript handling was already present | `3^(4)` retained as a single power |
| Row v, indices | Split sign/bracket order | `(-13)^(4)` |
| Row i, Base / Index | Already extracted as 3 / 4 | 3 / 4 retained, with explicit cell evidence |
| Row iv, Base / Index | Blank exercise cells | Still blank, never inferred as answers |

The earlier d45/d46 failures were not proved to be extraction failures: the requested cells already existed. Improved evidence does not by itself repair relevance or answer generation.

## Development retrieval comparison

| Run | Phase One all-reference-page hits / 50 | Phase Two all-reference-page hits / 50 | Median seconds | P95 seconds |
|---|---:|---:|---:|---:|
| filtered_dense | 48 | 47 | 0.976 | 2.187 |
| filtered_sparse | 49 | 49 | 1.156 | 2.156 |
| filtered_hybrid | 48 | 47 | 1.163 | 2.234 |
| filtered_hybrid_rerank | 48 | 47 | 1.188 | 2.296 |
| combined_hybrid | 45 | 44 | 1.148 | 2.453 |

These are nominated-page retrieval diagnostics, not semantic answer accuracy. An exact-duplicate supporting page is accepted consistently with Phase One. All-reference-page hits can miss a needed cell or retrieve an irrelevant passage from the right page.

## Hybrid answer correctness

All 120 hybrid results were adjudicated against the frozen source-reviewed facts. Identical answer bodies/statuses retain an earlier source judgement from Phase One or the matching Phase Two filtered response (ignoring citation-number/whitespace changes); other changed answered bodies have explicit new assistant judgements. Refusals are assessed against source answerability. This is a single-assistant review, not independent human adjudication, and no keyword-hit correctness scoring was used. It measures the local extractive fallback with answer_model=null, not a working generative/vision model.

| Metric | Phase One filtered | Phase Two filtered | Phase One combined | Phase Two combined |
|---|---:|---:|---:|---:|
| Fully correct answerable cases | 25/50 | 27/50 | 24/50 | 25/50 |
| Partially correct answerable cases | 3/50 | 3/50 | 3/50 | 3/50 |
| Correct refusals on unanswerable cases | 8/10 | 8/10 | 6/10 | 6/10 |
| High-confidence incorrect answered responses | 15 | 16 | 17 | 18 |
| False refusals | 9 | 6 | 10 | 8 |

Partial credit is separate from full correctness. Confidence is not a correctness judgement. Extraction and source provenance improvements do not establish question relevance, valid reasoning or correct abstention. No 100%-grounded-answer claim is made from copied excerpts or valid citation indexes.

The combined-corpus m04 case is a regression: filtering returns the correct XY = 6 cm construction, while combined retrieval selects area/PQR excerpts. The source fact remains intact; this contrast identifies a ranking/context-selection problem for Phase Four, not missing extraction. The exact ranking contribution is not isolated by this phase.

Nominated-page coverage also lost d51 in dense/hybrid/reranked filtered runs: other animal pages outrank the cow-image page. Sparse coverage is unchanged. The original page-one image and crops remain present and verified; visual descriptions/retrieval must be implemented in the following phases.

The frozen d55 wording needs clarification before final acceptance: the fourth power of 5 is not the second/third power of 5, but its value 625 is itself the perfect square 25². Labels were preserved for baseline comparability. The observed answer omits 625 under either interpretation, so it does not earn full credit.

## Targeted answer checks

Selected cases from the full semantic ledger:

| Case | Scope | Outcome | Finding |
|---|---|---|---|
| s04 | filtered | incorrect | A Cuscuta caption is attached to a statement about fungi lacking chlorophyll; the requested leafless-dodder explanation is absent. |
| m04 | filtered | correct | The three-side XYZ construction states XY = 6 cm; the additional angle-construction example does not contradict that value. |
| m05 | filtered | correct | The three-side XYZ construction explicitly states YZ = 4 cm. The preceding angle-construction excerpt supplies no contradictory YZ length. |
| i01 | filtered | partial | Retains the 5^4 example but does not explicitly assign the requested base/index roles. Partial credit follows the conservative Phase One treatment; complex surrounding notation remains unassessable. |
| i05 | filtered | incorrect | Refuses although the requested table cell contains 81. |
| i06 | filtered | incorrect | Refuses although the source shows 81/2401. |
| b05 | filtered | incorrect | Lists graph labels/axis ticks but does not read Vijay's 2012 bar as 55 quintals. |
| w08 | filtered | incorrect | Answers an absent telephone-number question with journey time, distance and speed facts instead of refusing. |
| d45 | filtered | incorrect | Returns rows iv/v/ii and their blank base cells rather than row i's Base = 3. The correct row i cell exists in extraction. |
| d46 | filtered | incorrect | Returns rows iv/v/ii rather than row i's Index = 4. The correct source cell exists in extraction. |
| d49 | filtered | correct | The 15/45/105 worked example now explicitly supplies GCD = 3 x 5 = 15. The later GCD = 4 belongs to a separately introduced product-1280 example. |
| d50 | filtered | correct | The 15/45/105 worked example explicitly supplies LCM = 3 x 3 x 5 x 7 = 315. |
| d57 | filtered | incorrect | Returns an instruction to record observations instead of acknowledging that no classroom temperature measurement is supplied. |
| d60 | filtered | correct | Correct refusal of a source-insufficient question. |
| s04 | combined | incorrect | A Cuscuta caption is attached to a statement about fungi lacking chlorophyll; the requested leafless-dodder explanation is absent. |
| m04 | combined | incorrect | Returns triangle-area and PQR construction excerpts, without the requested XYZ side XY = 6 cm. This is a combined-corpus distractor/ranking failure. |
| m05 | combined | incorrect | Returns area and PQR examples rather than XYZ side YZ = 4 cm. |
| i01 | combined | partial | Retains the 5^4 example but does not explicitly assign the requested base/index roles. Partial credit follows the conservative Phase One treatment; complex surrounding notation remains unassessable. |
| i05 | combined | incorrect | Refuses although the requested table cell contains 81. |
| i06 | combined | incorrect | Refuses although the source shows 81/2401. |
| b05 | combined | incorrect | Lists graph labels/axis ticks but does not read Vijay's 2012 bar as 55 quintals. |
| w08 | combined | incorrect | Answers an absent telephone-number question with a school sapling-count statement from another context, rather than refusing. |
| d45 | combined | incorrect | Returns rows iv/v/ii and their blank base cells rather than row i's Base = 3. The correct row i cell exists in extraction. |
| d46 | combined | incorrect | Returns rows iv/v/ii rather than row i's Index = 4. The correct source cell exists in extraction. |
| d49 | combined | correct | The 15/45/105 worked example now explicitly supplies GCD = 3 x 5 = 15. The later GCD = 4 belongs to a separately introduced product-1280 example. |
| d50 | combined | correct | The 15/45/105 worked example explicitly supplies LCM = 3 x 3 x 5 x 7 = 315. |
| d57 | combined | incorrect | Returns an instruction to record observations instead of acknowledging that no classroom temperature measurement is supplied. |
| d60 | combined | correct | Correct refusal of a source-insufficient question. |

Complete new answer bodies and original expected facts are saved in `answers_for_review.json`; all judgements and response hashes are in `semantic_review.json`.

## Completion gates and remaining limits

- Targeted extraction repairs, raw/normalized evidence, mixed-page OCR, explicit processing states, table-cell provenance, saved visual assets, full corpus ingestion, software regression and development-run contracts passed.
- Page renders are exhaustive; semantic OCR transcription and visual interpretation are not. OCR can misread text at apparently high confidence. Accepted lines retain their original scores.
- Ruled tables use the first detected row as a header, explicitly recorded as an assumption. Raster-only table topology remains in images/OCR text for the later vision route. Borderless tables, complex nested math, some private-font extensible brackets and semantic figure segmentation are not universally solved. Unknown glyphs remain observable; raw text and page/region images support later vision recovery.
- Saving axes/labels does not establish a graph’s bar height or a diagram relationship. Phase Three must add and verify text/vision inference; later phases must repair relevance, multi-passage synthesis, answerability and confidence.
- Pre-existing nonfatal Chroma telemetry compatibility errors (`capture() takes 1 positional argument but 3 were given`) still appear at startup. They did not prevent indexing/querying in these runs; dependency/operations cleanup belongs to Phase Seven. The additional region OCR also increases ingestion cost; this run is not a cold performance benchmark.
- Existing unrelated changes in the working tree were preserved. This phase does not claim all possible PDF edge cases or showcase readiness.

## Storage, migration and reproduction

The integrated app is served locally at http://127.0.0.1:9828 using isolated Phase Two storage. Existing user indexes and the standard app were not replaced. New extraction artifacts use `pdf_assets/v2/<PDF SHA-256>/`; older indexes remain readable. Older uploads require fresh ingestion to gain version 2 evidence. No destructive automatic migration was added.

Commands used for the fresh, unsealed run (from the project root):

```powershell
.venv\Scripts\python.exe evals/pdf_phase2/serve.py
# In a second shell, only for a fresh empty Phase Two runtime:
.venv\Scripts\python.exe evals/pdf_phase2/run.py ingest
.venv\Scripts\python.exe evals/pdf_phase2/run.py evaluate --scope filtered
.venv\Scripts\python.exe evals/pdf_phase2/run.py evaluate --scope combined --mode hybrid
.venv\Scripts\python.exe evals/pdf_phase2/audit.py
.venv\Scripts\python.exe evals/pdf_phase2/compare.py
```

For the delivered sealed baseline, verify without rewriting results, or repeat questions into a separate run directory:

```powershell
.venv\Scripts\python.exe evals/pdf_phase2/validate.py
.venv\Scripts\python.exe evals/pdf_phase2/run.py evaluate --scope filtered --run-tag repeat_01
.venv\Scripts\python.exe evals/pdf_phase2/run.py evaluate --scope combined --mode hybrid --run-tag repeat_01
```

The seal includes an archive of the executed backend source, requirements and extraction tests under `data/local_debug/phase2/source_snapshot/`. Later phases should use their own runtime/results directory. After intentional backend changes, `validate.py --artifacts-only` verifies historical evidence against that archived source without requiring current backend files to stay frozen.

The five completed final-code ingestions are distinct from the retained intermediate attempts. The final server snapshot identifies the exact backend bytes used.

## Evidence artifacts

- [Extraction and asset audit](../data/local_debug/phase2/extraction_audit.json)
- [Development comparison](../data/local_debug/phase2/comparison.json)
- [Targeted source-based answer review](../data/local_debug/phase2/target_review.json)
- [All hybrid semantic judgements](../data/local_debug/phase2/semantic_review.json)
- [All hybrid answers for review](../data/local_debug/phase2/answers_for_review.json)
- [Final ingestion records](../data/local_debug/phase2/ingestion.json)
- [Implementation boundaries](PHASE2_IMPLEMENTATION_NOTES.md)
- [Added regression cases](../tests/test_pdf_phase2_extraction.py)

**Next:** Phase Three can begin using the versioned text, cell evidence and visual assets. It must demonstrate working inference and relevant, source-supported answers rather than treating successful extraction as successful QA.
