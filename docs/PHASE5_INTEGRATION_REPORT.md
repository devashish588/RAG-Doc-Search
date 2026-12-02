# Local PDF Phase Five: integration and showcase acceptance

Date: 2–3 December 2026. Original blind acceptance FAILED: 44/80 fully correct responses (55%), below the required 90%. Software and lifecycle success do not establish answer accuracy. Post-blind remediation and known-question diagnostics are recorded separately below.

## Fresh-upload integration

The assistant uploaded all five original PDFs through the local API into a new isolated store. Extraction and indexing ran again; earlier indexes, OCR caches and visual hints were not copied into this store. The first diagnostic attempt remains separate. The final store is `data/local_debug/phase5/runtime_final`, served on loopback port 9831.

| Original PDF | Physical pages | Indexed chunks | Extracted tables | Visual search hints |
| --- | ---: | ---: | ---: | ---: |
| General Science Mini Book | 21 | 82 | 7 | 16 |
| Mathematics Mini Book | 27 | 88 | 14 | 22 |
| Mathematics Performace Checker | 12 | 58 | 8 | 10 |
| Mathematics | 116 | 457 | 63 | 89 |
| Worst cases, 7th science | 12 | 60 | 5 | 10 |
| Total | 188 | 745 | 97 | 147 |

The last queued PDF completed about 37 minutes 41 seconds after polling began. These are actual fresh uploads, not a replay of saved answers. All original PDF file hashes are retained locally. Every page retains its original rendered image and source metadata; unknown glyph/layout warnings remain explicit rather than being silently corrected.

## Failures found and repaired

- Normal uploads never built the visual retrieval hints used by Phase Three's evaluation helper. The ingestion pipeline now prepares question-independent descriptions and progress messages itself. Descriptions remain separate search hints; factual answers still require native source quotes or original image proofs. Model outages leave explicit incomplete hint coverage.
- Duplicate detection ignored indexed documents and the indexing state. Identical bytes now conflict across queued, processing, indexing and completed states, including renamed copies. Failed uploads remain retryable.
- User deletion could race a worker and leave late index writes. Both delete routes now reject active jobs; the interface disables their Delete buttons. Completed deletion removes dense/BM25 records and visual hints, and revokes evidence access.
- Oversized uploads attempted to unlink an open Windows file, causing HTTP 500 and leaving a partial upload. A shared writer now closes first, removes partial data on errors/cancellation and returns 413 consistently on both routes. The original failed partial is retained only as private diagnostic evidence.
- Invalid controls displayed serialized objects instead of a useful error. The interface now validates bounds and formats structured validation messages. It also clears stale output, prevents duplicate searches, shows elapsed checking time and uses understandable fixed abstention wording without invented scores.
- The public API accepted 50 results and 2,000 characters while its internal request model allowed only 20 and 1,000. The internal boundary now honors the advertised limits. The resulting 50-context request then exposed a real 18,212-token prompt against the 8,192-token model window. Local draft input now uses at most five passages and a byte budget; omitted contexts are explicit and cannot be cited by the draft. All retrieved passages remain inspectable and available to the separately bounded checker. The same live 50-result HCF request then returned the correct checked answer.
- An unverified explanation attached to an abstention could itself introduce a factual assertion. Displayed abstentions now use a fixed message; model explanations remain labeled diagnostics.
- The sticky form covered answers at narrow widths, and a fixed evidence-panel height clipped graph axes. The form now scrolls normally below the desktop breakpoint, and proof cards use normal page scrolling. The interface defaults to the tested hybrid/five-result profile.

## Validation

The pre-blind software run passed 783 tests with 302 inherited warnings. Windows upload cleanup, cancellation, public/internal bounds, omitted-context citations, Unicode budget handling, visual hints, deletion and frontend lifecycle checks are included. The actual PowerShell launcher started successfully against separate empty storage. Two unused installed packages, pymupdf4llm and pymupdf-layout, conflicted with the project's pinned PyMuPDF version and were removed from this virtual environment. The resulting dependency check passed for 130 installed packages, recorded in `requirements-local-windows.lock.txt`. A rejected preflight freeze is retained separately; labels were not opened until the corrected accepted freeze.

Live lifecycle checks passed 17/17: duplicates, both oversized-upload routes, invalid extension, corrupt/empty/blank/encrypted PDFs, scanned-PDF OCR and answering, active deletion and completed cleanup. Five additional live API checks covered malformed requests and isolation of a deleted source. Actual model outage/recovery withheld an answer and then recovered. Restart preserved the five completed documents and returned a checked answer from a cold model.

Actual browser checks covered source quotes, missing facts, duplicate upload through the file chooser, input validation, the actual Index-column row, a selected cow image, the original wheat graph, loading recovery, defaults and filters. The full graph's axes, legend and years were visible after the layout fix at the observed 617-pixel width. This is desktop/narrow-layout coverage, not a complete phone-device or WCAG audit.

Before opening held-out labels, the accepted freeze recorded 106 source files and 3,019 corpus files, dependency versions and the model/runtime configuration. Development review passed 120/120 responses across filtered and combined searches, with median latency about 5.4 seconds. That development result did not generalize to the blind questions.

The original blind run executed 40 questions in each of two scopes exactly once. Each scope scored 22/40; total full credit was 44/80 (55%). The other responses comprised seven partial answers, two wrong-page answers, 21 false abstentions and six calculation/runtime failures. Partial answers receive no full credit. Source provenance audits found no mismatched quote/image bytes, but that did not detect semantic incompleteness or the wrong requested page. The two wrong-page answers concerned a cover request answered from an inside illustration: agreement between models on an image does not prove that the image answers the question.

All original responses, judgments, accepted freeze, archived source and associated checks remain sealed: 127 files were reverified without changes after remediation. Run `python evals/pdf_phase5/verify_original_blind.py` to check integrity. Its success preserves the failed accuracy result; it is not acceptance success.

Resource sampling was incomplete and does not certify continuous load performance. The acceptance sampler recorded 1,913 observations, maximum GPU use 5,078 MiB, minimum GPU free memory 917 MiB and minimum available RAM 9 MiB. Its elapsed wall time includes an interruption; recorded sampling coverage and gaps must not be presented as an uninterrupted acceptance run. This machine can exhaust RAM during prolonged work.

## Post-blind remediation

Independent regression fixtures exposed and repaired prefix-only clipping in both generation and proof selection; relevant facts near the end of a passage are now available to both stages. Native table lookups cannot choose an image-only answer basis. Explicit front/back-cover questions route to registered first/last physical pages, use full page images and reject inside-page proofs. Compound questions can select up to four source claims, and a checked calculation can retain additional requested source facts. The checker explicitly evaluates every requested output and treats document statements as authoritative for source-based questions while still rejecting wrong entities and rows.

The final post-fix suite passed 792 tests with 302 inherited warnings. A further independent native-model test exposed the proof-selection clipping defect, which was then reproduced as a failing regression and repaired. All four end-to-end synthetic cases now pass: long-passage tail facts, two requested subjects, a table lookup and a fictional archive statement. Twelve independent real-model grounding controls and five synthetic generation controls also passed. These small controls establish the tested behavior, not unseen accuracy.

Previously exposed questions are rechecked only under `remediation/known_set_diagnostics`. They are known-set regression diagnostics and cannot replace the original 55% blind score. Showcase readiness remains unaccepted until a newly frozen, genuinely unseen evaluation meets the original accuracy and grounding requirements.

The completed post-fix recheck scored 26/40 in each scope: **52/80 (65%) on the exposed known set**, with two partial answers, 24 false abstentions and two calculation failures. Quote/image provenance audits again found zero mismatches. Cover identification, selected frequency-table rows, a tail definition and both investment ratios now pass. Two formerly correct question types regressed to false abstentions in both scopes; those four regressions are retained in the result. This is an improvement on known questions, with unresolved failures, and does not meet the 90% target.

Remaining work includes safe recovery from unsupported model-generated arithmetic syntax; completeness for questions requiring several derived quantities and explanations; reliable semantic judgments of comparisons; and visual interpretation of dense sector diagrams. These require separate regression fixtures and native-model checks before another source freeze. Promoting an answered status or a model's own support judgment to full credit would conceal these failures.

## Reproduction and limits

Use the [showcase guide and demonstration](PHASE5_SHOWCASE_GUIDE.md) and [original Phase Five prompt](PHASE5_LOCAL_PDF_PROMPT.md). Portable checks use `python -m pytest -q`; Node is needed for the frontend contract test. Live replay and seal validation require the original local PDFs, datasets and runtime artifacts, which are deliberately excluded from Git.

The tested machine has a 6 GB RTX 3060 Laptop GPU and 16 GB RAM. The showcase profile uses 37 GPU layers, batch 16 and context 8192. Conservative library defaults remain available; full CPU performance and other hardware are not accepted by this run. Ingestion can be slow and RAM headroom can be tight when other applications are active. Resource sampling must state its actual coverage and interruptions.

Model checks and blind visual rereads remain fallible judgments. Literal excerpts can be broad and can preserve layout artifacts. These five PDFs and the frozen question sets do not establish universal PDF accuracy or production deployment readiness. Earlier Phase Two/Three seals and Phase Four's immutable evidence/archived source remain preserved. Raw PDFs, labels, databases, models, credentials and private results are not published.
