# Local PDF Phase Four: grounding and citations

Date: 2 December 2026. Phase Four development acceptance passed. This is a grounding repair milestone, with fresh-upload integration and held-out showcase acceptance reserved for Phase Five.

## What changed

The local generation boundary now withholds unchecked drafts. It binds each factual claim to an actual source quote, records its normalized span and document/page/chunk provenance, and exposes claim-specific citations through the API and interface. Factual wording comes from complete source excerpts rather than unrestricted model paraphrases. PDF equation lines are preserved as contiguous source blocks. Deterministic calculations retain their original premises, result and units. A narrow, positive binomial naming rule can assign genus/species from a matching scientific-name cell, with both premises quoted and a distinct `source_rule_checked` status.

Visual answers undergo a blind second read of the same original image bytes. Numerical disagreement, ambiguous quantities, changed assets or invalid image indexes withhold the answer. Image proofs identify the selected supporting crop; neighboring illustrations remain available as input diagnostics but are omitted from the answer's proof cards. Model-checked answers have no invented confidence or semantic-grounding score.

## Failures found and repaired

- A model approved an unsupported chlorophyll claim transferred from a neighboring organism. A separately tested [NLI model](https://huggingface.co/cross-encoder/nli-deberta-v3-small) also approved that control. Neither agreement nor a high model score is used as proof. Source-excerpt constraints now prevent that factual rewrite.
- Partial comparisons were accepted as complete. Explicit necessary subject coverage, retrieval of missing literal passages and a combined-evidence completeness check now cover all requested subjects.
- A genus/species answer omitted the naming rule or left the assignment implicit. The validated source rule and named cell now support an explicit assignment.
- Rewritten quotations, incorrect generated source indexes and duplicated passages caused false refusals. Source IDs now determine exact text and preserve the actual originating context.
- Sentence-only extraction missed formulas and values laid out over native PDF lines. Equation blocks now survive the final source attestation.
- Numbered PDF list items inherited a preceding, different subject. Item boundaries are now preserved before whitespace normalization, so the angle-bisector definition stays separate from the perpendicular-bisector definition.
- A real table heading was accepted as an answer to an Index-column question. Explicit column and numbered-row coverage now constrains eligible excerpts and final answers. This failure was found by content review despite passing response-count and provenance checks.
- Large Unicode math prompts caused real HTTP 400 context-overflow errors. Evidence selection now respects a conservative input byte budget; oversized inputs fail closed.
- A valid diagram answer containing both distance and time disagreed textually with a shorter read. The checker now retains only the requested, agreed quantity and rejects competing values or units.
- A neighboring horse illustration appeared among the cow answer's proofs. The blind read now selects the supporting image, and the interface renders those selected proofs.
- Resuming an evaluation could overwrite source provenance. Resume now refuses changed or missing source hashes before writing evidence.
- A final combined-corpus run refused a displacement question because approximate dense retrieval missed its known nearest passage. Identical query vectors reproduced the miss across fresh processes: the 20-candidate search found the passage in 6/8 probes, while 128 and 256 found it in 8/8. The default candidate pool is now 128; vectors and the stored corpus were not rebuilt. Explicit configuration overrides remain supported. This is an empirical recall repair, not a guarantee about arbitrary indexes.
- A legacy route regression depended on another test module having populated the index. It now seeds and removes its own isolated control document and also passes when run alone.
- A long mixed text/image run exhausted GPU memory during verification. The unchecked answer was withheld. Generation and verification now share a lower-memory profile (`num_batch=64`, `num_gpu=32`, context 8192) using supported [Ollama API options](https://github.com/ollama/ollama/blob/main/docs/api.md). One retry of the identical request is permitted only for a reported CUDA out-of-memory HTTP 500; unrelated errors and exhausted recovery still fail closed. Operational retry metadata/logs are separate from answer confidence. CPU and batch overrides remain explicit configuration.

## Validation scope

The portable software suite is `python -m pytest -q` (or explicitly `python -m pytest tests -q`). Default discovery is now configured to use `tests/`. Previously, a root-level invocation imported historical executable evaluation scripts and exited during collection; that failed attempt was retained. Executable corpus/production probes under `evals/` are run separately.

The development evaluation uses the frozen 60-question development dataset in filtered and combined modes. The five original PDFs, their 188-page persisted evidence and 745 chunks are reused; this phase does not claim a new ingestion run. The 40 held-out questions remain unopened and unexecuted. Earlier Phase Two and Three seals remain intact.

Final run: `data/local_debug/phase4/development_attempt08`. Earlier runs are retained with their failures, including retrieval/list-boundary refusals, the heading-only table answer and a GPU out-of-memory failure; they are not counted as passing acceptance. Source snapshots, original response JSON, manual review, provenance audit, controls, outage/recovery and software logs are covered by the final local results seal. PDFs, datasets, model weights, databases, credentials and raw private evaluation records are excluded from Git publication.

## Acceptance results

| Check | Final result |
| --- | --- |
| Portable software suite, root `python -m pytest -q` | 750 passed, 302 warnings; 53.28 seconds |
| Frozen development, source-filtered | 60/60 reviewed: 50 correct supported answers, 10 appropriate abstentions |
| Frozen development, combined corpus | 60/60 reviewed: 50 correct supported answers, 10 appropriate abstentions |
| Source provenance | Zero audit errors; 98 quote checks and 18 original image checks across both modes |
| Real-model adversarial controls | 12/12 passed, including entity transfer, unsupported additions, missing premises, source instructions and visual disagreement |
| Retrieval after fresh process starts | 24/24 checks across eight processes |
| Checker outage and recovery | 2/2 passed: unavailable checker withheld draft; restored endpoint returned checked answer |
| Desktop browser observations | Five checks passed: quote card, original diagram, source-rule label, selected cow image and submit/loading state |

Every final answer was reviewed for required facts, completeness and actual evidence support, separately from the provenance audit. The review accepts faithful broad excerpts and mathematical equivalence; it does not require polished wording. The browser observations were retained from the identical frontend hash, not repeated or represented as extra coverage after backend memory repairs. The model was Ollama 0.40.19 with `qwen3-vl:4b-instruct`, digest `84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`.

Median API latency was 7.312 seconds filtered and 7.954 seconds combined. Some image requests took about a minute. Partial resource sampling (423 samples over 900 seconds, not the complete run) observed at most 3705 MiB GPU use, at least 2290 MiB free GPU memory and as little as 179 MiB available system RAM. The lower-memory profile completed all 120 requests without an unrecovered model failure; this does not establish comfortable RAM headroom or showcase latency. No unrelated application was stopped during this phase.

Local evidence validation: `python evals/pdf_phase4/validate.py --current`. Earlier Phase Two/Three validators remain historical checks; their older source snapshots are intentionally different from current code. The next authorized implementation is described in [the Phase Five prompt](PHASE5_LOCAL_PDF_PROMPT.md).

## Practical limits

Literal excerpts can be broader than the requested fact and can retain PDF layout artifacts. Visual reread agreement remains a model judgment, not an independent proof about pixels. The constrained naming derivation recognizes only its explicit source grammar; other reasoning still requires sufficient retrieved evidence. Development results do not establish held-out accuracy, support for arbitrary PDFs, mobile accessibility, or production deployment readiness. Phase Five should perform that final generalization and showcase acceptance.
