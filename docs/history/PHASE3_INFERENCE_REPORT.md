# Phase Three: local text and vision inference

Status: implementation and the local integration tests are complete. PDF answer-accuracy and semantic-grounding acceptance are **not complete**; this project is not yet ready to showcase as a reliable PDF question-answering system.

## What now works

The app runs locally at http://127.0.0.1:9829 with all five supplied PDFs, 188 pages and 745 indexed chunks. The original PDF hashes match their ingestion manifests. The registry and index survived an app restart. Historical Phase One/Two evidence was preserved and the Phase Two artifact validator passes.

Local generation uses Ollama v0.40.19 and qwen3-vl:4b-instruct, Q4_K_M, model digest `84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`. PDF requests go only to loopback. The runtime disables cloud inference; the app disables cloud provider keys. There is no silent extractive fallback when local inference fails.

Original page images and selected table/graph crops accompany the retrieved text. Responses identify physical page, source, context index, image hash, coordinates and evidence asset. The frontend displays generation mode, explicit failures/abstentions and source-image cards. Generated visual descriptions are retrieval hints, not source facts. Their source must still be registered and complete, so a deleted document cannot return through a stale hint.

Structured output validates citation indexes. A bounded exact-arithmetic interpreter supports integer arithmetic, rational results, powers, GCD and LCM, with source operand checks. A supplied expression is evaluated even when the model mislabels its basis. Unsupported expressions fail visibly. This does not establish that the model chose the correct expression or extracted every operand correctly.

Local answers have **no confidence score or semantic-grounding score**. Citations are explicitly unverified. Text similarity cannot verify a photograph, graph or derived calculation. A real model-generated answer and a valid citation index are not proof of factual support.

## Executed tests and results

- Final full software regression: **663 passed**, 298 warnings. Focused local-inference suite: **50 passed**. These include loopback restrictions, cloud-name rejection, malformed responses, invalid citations, timeout/failure visibility, no fallback, bounded calculations, source operands, image paths, crop provenance, source filtering, deleted-source hints, and explicit truncation metadata.
- Real-model independent controls: **5/5 passed** before and after a runtime restart: text identifier, missing information, graph value 35, printed fraction 81/625, and exact calculation 5**4 = 625.
- All **120** development queries executed: the frozen 60 questions with source filters and again across the combined corpus. Every HTTP request returned a structured response. All citation-index/visible-context contracts passed, and all source-filtered contexts stayed within the selected document.
- All 120 answers were reviewed against the frozen development questions and required facts. Response status is part of correctness: correct words inside an insufficient-context response count as a false refusal. Content correctness is separate from semantic citation grounding, which is not exhaustively verified.
- All 40 held-out questions remain unexecuted and their labels were not used for model tuning or visual descriptions.

| Measure | Phase Two filtered | Phase Three filtered | Phase Two combined | Phase Three combined |
|---|---:|---:|---:|---:|
| Correct answerable questions | 27/50 (54%) | 39/50 (78%) | 25/50 (50%) | 37/50 (74%) |
| Partial answers | 3 | 1 | 3 | 1 |
| Correct unanswerable abstentions | 8/10 | 10/10 | 6/10 | 10/10 |
| Visual questions correct | 0/9 | 5/9 | 0/9 | 5/9 |
| Phase Three false refusals | — | 7 | — | 8 |
| Phase Three inference failures | — | 2 | — | 3 |

The partial case is d55: 625 is returned but the requested exponent classification is omitted. Its frozen wording also needs a future clarification: 625 is itself 25 squared, while the intended rubric classifies exponent 4 as neither exponent 2 nor exponent 3. The frozen labels were not silently changed.

Observed median request latency: 2.961 seconds filtered and 2.836 seconds combined. These are descriptive measurements from this development run, not an isolated load-test result.

## Runtime failures found and repaired

The machine has an RTX 3060 Laptop GPU with 6 GB VRAM and about 15.65 GB RAM. Initial inference failed in CUDA kernel compilation and CPU/GPU allocation. The selected runtime uses bundled CUDA 12, flash attention, q8_0 KV cache, memory-mapped weights and batch 128. The model reports about 3.29 GiB resident on GPU at context 8192; this is model residency, not measured peak process memory.

Verified obsolete servers for this project were stopped. OneDrive held about 6.5 GB of committed memory; it was temporarily stopped with explicit user approval, then restarted after testing. Other applications were preserved. The smaller 2B model was tested but was not selected because its controls were worse.

A 4096-token configuration passed simple controls but failed real math requests requiring about 5038 input tokens. That incomplete attempt is preserved separately. Context was increased to 8192, controls rerun, and all 120 final queries restarted from the beginning. Final inputs allow 900 text characters per result and two images by default; truncated text indexes are exposed. Output is limited to 450 tokens. Context/output bounds can still cause explicit failures on future requests.

Visual description creation also exposed a Windows console encoding failure and an output-budget limit. Logging was repaired and checkpointed indexing resumed. The final index contains 147 candidate pages, 115 unique image hashes and 30 NONE descriptions. The description budget changed from 200 to 350 tokens during construction. This is retrieval coverage, not proof that all visual semantics on 188 pages were captured; extraction completeness flags remain conservative.

The actual model service was stopped to test an outage: the app returned status failed / inference_failed, without fallback. After runtime restart, the table question answered correctly, five documents remained available and all five real-model controls passed again. OneDrive restart was verified.

The browser test verified source selection, hybrid search, Enter submission, answered/insufficient-context states, the correct Lotus table answer and visible evidence cards. Linked PNGs were also decoded successfully through HTTP. Health responded in 0.125 seconds during an inference request. Full desktop/mobile acceptance and exhaustive browser-upload/failure testing remain later work; this report does not claim those were completed.

## Remaining failures and required next work

1. **Citation support:** s01 and s02 return correct chart facts but cite page 12 instead of the chart on page 11. Claim-to-passage/region verification is still required. Genus/species synthesis also needs both the naming rule and table evidence. Additional statements, such as the chlorophyll explanation in s04, need explicit support checks.
2. **False refusal and synthesis:** s03, d44 and d53 illustrate unsupported distinctions between chart/table formats, status false even when answer words are present, and refusal to combine two available passages. Retrieval alone does not repair these.
3. **Visual precision and figure binding:** b06 is 450 instead of 45 in the filtered run; w02 is missed in both runs. d51 retrieves the correct page but attends to the distance diagram or demands literal text confirming a grazing cow. Region selection, appropriate crop scale and visual claim verification are required.
4. **Formula/calculation routing:** b07 incorrectly routes a symbolic formula into the numeric tool. d50 fails source-operand validation. These are explicit failures, not successful answers. Combined i04 exceeded its output budget and was rejected.
5. **Combined retrieval and completion:** combined m04 answers 7.3 instead of 6 cm; m05 and w01 are refused. d55 omits part of the question. Source/figure/entity binding and complete multi-part answers need regression cases and repair.

The next phase should repair these recorded cases and verify every claimed fact against the exact cited text or image region before calibrating confidence. Passing software tests does not remove these accuracy failures. No zero-hallucination, full grounding or showcase-readiness claim is justified yet.

## Run the existing local installation

Start the project-private model service with `.venv\Scripts\python.exe evals/pdf_phase3/model_runtime.py start`, then start the app with `.venv\Scripts\python.exe evals/pdf_phase3/serve.py`. The already downloaded runtime/models and persisted Phase Three PDF indexes are required. The runtime files came from the official [Ollama release](https://github.com/ollama/ollama/releases/tag/v0.40.19); model metadata is recorded locally. See the official [model entry](https://ollama.com/library/qwen3-vl:4b-instruct), [chat API](https://docs.ollama.com/api/chat) and [local runtime configuration](https://docs.ollama.com/faq) for their contracts.

## Evidence

- [All filtered responses](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/filtered_hybrid.json>)
- [All combined responses](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/combined_hybrid.json>)
- [120 manual semantic judgements](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/semantic_review.json>)
- [Comparison metrics](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/comparison.json>)
- [Response contract audit](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/contract_summary.json>)
- [Real model controls](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/real_model_controls.json>)
- [Outage and recovery](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/runtime_recovery.json>)
- [Live API/image integration](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/live_integration.json>)
- [Original PDF integrity](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/corpus_integrity.json>)
- [Executed source hashes](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/evaluation_source_hashes.json>)
- [Preserved failed 4096-token attempt](<D:/Ai course/Projects/RAG Document Search/data/local_debug/phase3/attempt_4096/filtered_hybrid.json>)
