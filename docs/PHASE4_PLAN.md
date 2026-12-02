# Phase Four: claim grounding and citations

Scope: implement a loopback-only, fail-closed verification stage after local generation. Preserve prior seals, local PDF assets and the 40 held-out labels. Do not use the legacy cosine/keyword verifier to certify generated claims or pixels.

Decision: code-change. The local response currently maps an entire answer to model-selected context indexes without checking each factual claim. Fix the canonical local-generation boundary and its API consumer; avoid corpus-specific answer replacements.

TDD Route: strict for the new proof validator, fail-closed orchestration and API claim/citation contract. First record failing tests, then implement; software checks do not replace real-model/PDF acceptance.

1. Validate exact source quotations and provenance; resolve actual quote locations without trusting generated indexes. Retain explicit evidence for each claim.
2. Reconstruct a concise answer from evidence-backed claims, with a separate local semantic check for entity binding, entailment and question completeness. Keep this labeled model-checked, not a mathematical guarantee or calibrated confidence score.
3. Check original image inputs separately for visual answers. Do not use text similarity as proof of image meaning. Preserve deterministic calculation values, units and source premises.
4. Fail closed on unavailable checks, fabricated proof, unsupported claims or incomplete answers. Permit one bounded repair attempt, retaining diagnostic outcomes.
5. Expose per-claim quotes/citations in the API and UI while keeping confidence and legacy grounding scores absent.
6. Run adversarial controls, targeted recorded defects, all 120 development requests, full software regression, asset checks and actual outage/recovery. Source-filter leakage is forbidden. Record strict manual claim/citation judgements separately from value/entity matching.
7. Write PHASE4_GROUNDING_REPORT.md and archive source hashes/results. Push only if all required acceptance checks pass. Preserve all unrelated workspace files.

Acceptance requires no known unsupported additions, correct/complete requested facts, adequate and relevant citations, explicit abstention for missing evidence, actual calculation/unit provenance, matching image inputs, and no silent fallback after verification failure. Same-model agreement alone is not sufficient evidence of acceptance: manually compare outputs and citations with the PDF evidence.

Implementation decisions from real failures: unrestricted answer rewriting and same-model self-judgment both approved a neighboring organism's fact. A separately downloaded NLI model also failed the entity-binding control and was rejected as a production gate. Factual answers now select complete literal source units, including native equation line blocks; calculations retain bounded exact arithmetic. A narrow positive naming-rule grammar permits a deterministic first-word/second-word assignment only when the matching scientific-name cell and the printed rule are both retrieved. Visual answers use a blind second read, quantity agreement and original image hashes, with selected-image proofs. These remain model judgments about pixels, not a general accuracy guarantee. Prompt inputs have a conservative UTF-8 byte budget and preserve original units rather than truncating their statements.
