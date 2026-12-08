# Phase Six: accuracy and grounding recovery

Date: 3 December 2026. Implementation and local testing finished; **accuracy acceptance failed**. The project is not accepted for showcase readiness. The [implementation prompt](PHASE6_ACCURACY_PROMPT.md) defines this phase.

## Verification results

The final software suite passed **821 tests**, with 302 warnings. Independent native-model controls passed 7/7; adversarial grounding controls passed 12/12; synthetic generation controls passed 5/5. Software/control success does not establish general answer accuracy.

The assistant executed all PDF questions locally. The unchanged five-PDF corpus contains 188 pages, 745 chunks, 97 tables and 147 question-independent visual hints. Phase Six reused this preserved corpus rather than claiming fresh ingestion. Inference used loopback Ollama 0.40.19, qwen3-vl:4b-instruct, context 8192, temperature 0 and seed 42 on a 6 GB RTX 3060 Laptop GPU and 16 GB RAM. No cloud inference or unrelated application shutdown was used in this phase.

Each question ran with its document filter and across the combined corpus. These are correlated responses, not independent questions. Partial answers receive no full credit.

| Evaluation | Questions / responses | Full credit | Partial | False abstentions | Wrong/unsupported responses | Runtime failures | Median / p95 seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previously exposed | 40 / 80 | 58 (72.5%) | 5 | 17 | 0 observed | 0 | 5.953 / 11.781 |
| Development | 60 / 120 | 117 (97.5%) | 0 | 3 | 0 observed | 0 | 5.992 / 13.046 |
| New prospective | 20 / 40 | 26 (65%) | 2 | 6 | 4 | 2 | 5.804 / 11.906 |

The prospective target was at least 90% full credit, zero unsupported responses and zero unrecovered runtime failures. **All three accuracy/reliability conditions failed.** Four incorrect responses came from two questions in both scopes; the metric counts affected responses, not incorrect clauses.

The original Phase Five blind result remains **44/80 (55%)** and its subsequent exposed-question result remains **52/80 (65%)**. Phase Six's exposed improvement is not a new blind score. Development regressed from its prior 120/120: one comparison abstained in both scopes and one power calculation abstained in combined scope.

Final source, corpus, model and dependencies were frozen before the prospective questions were authored. Four questions per PDF were used, with no exact duplicates against earlier or withdrawn questions. Some pages and concepts overlap. The same assistant authored and reviewed questions on the same PDFs: this is a source-frozen prospective check, **not an external blind benchmark**. No tuning or outcome reruns followed it. Grading accepted a valid mathematical example expressing a requested method and did not demand an unrequested explanation for a direction-only question.

All three final response sets passed quote/span/image-byte provenance audits with zero mismatches. Real source bytes did not prevent semantic errors. Changed development answers and all prospective answers received source-based review, with relevant original image inspection. An answered status or matching hash alone earned no credit.

## Implemented repairs

- Exact decimal arithmetic uses original lexical literals and fractions. Complete signed values, grouped thousands including Indian grouping, Unicode minus and quantities touching units are handled. Fraction numerators, identifier interiors and scientific-notation fragments cannot authorize unrelated scalars. Bounded AST, numeric, exponent and result limits remain; model code is never executed.
- Recoverable expression errors allow one additional draft against the same sources. First rejected expression/error and attempt metadata are retained. Math instructions require original operands and remain separate from ordinary text instructions. Transport errors are not silently retried by this repair.
- Each calculation claim needs its own numeric premises or printed result. Another claim cannot lend evidence. Proof budgeting protects complete premises and square/cube naming rules within the existing 6,500-byte limit.
- Native facts alongside calculations retain deterministic source bindings. Typed power classification uses one trusted claim with its derivation and required definitions, reducing duplicated semantic-check context.
- Supported claim subsets require fresh proof, math, requested-part and semantic completeness checks. Pruning alone cannot accept an answer. Operational failures remain explicit.
- Comparison handling recognizes contrast/with phrasing and can replace redundant candidate units while preserving covered subjects within the claim limit. This improves coverage but does not guarantee multi-part completeness.

Twenty-nine added regression cases cover these boundaries, malicious expressions, bounded retries, omitted premises, proof borrowing, partial-answer pruning, source bindings and proper-name abstention. A candidate draft-abstention recovery path was **removed** after accepting a generic school description for a missing proper name. Final code preserves draft abstentions; that unsafe candidate is not a shipped feature.

## Remaining failures

| Failure | Observed evidence | Required follow-up |
|---|---|---|
| Table cell roles and merged headers | Juice arithmetic selected wrong rows/columns and returned 26 or 30 instead of 22 | Preserve header/row/column identities and validate operand roles |
| Visual comparison | Both visual reads listed extra classes despite a correct original school chart crop | Structured legend/series/value extraction and comparison checks; model agreement is insufficient |
| Context selection | Retrieved ozone passage held the answer outside the selected 900-character window | Select complete paragraphs and resolve antecedents before drafting |
| Figure/caption binding | Animal crop omitted its own caption and included a neighboring caption | Bind captions to figures and expand identifying context |
| Percentage reasoning/citations | Interest problem failed on an unprinted normalization constant or incomplete operand citations | Typed percentage/unit derivations with complete source bindings |
| Proof selection | Correct work calculation was withheld after proof omitted force/distance passages | Bind each quantity to its precise source span before calculation |
| Multi-part completeness | Literacy comparison returned only one state's value; other comparisons abstained | Track requested parts and verify evidence coverage |

Some accepted mathematical answers still include redundant excerpts. Semantic checks can accept wrong evidence or reject correct evidence. Arbitrary PDF generalization and polished presentation remain unverified.

## Preserved attempts and evidence

Three preliminary source versions retain their separately labeled attempt01/02/03 outputs, partial runs and rejected abstention recovery. Three prospective sets totaling 65 questions were withdrawn **before any model request** on those sets. They have no scores and were not reused as the final set.

Final attempt04 completed 80 exposed and 120 development requests. A private queue scaffold failed while reading actively written JSON before launching any prospective request. Its interruption record confirms zero requests. Direct module execution subsequently ran prospective04 once, producing the final 40 responses above. The broken queue scaffold is excluded from published helpers. Failed attempts are not silently replaced by favorable scores.

The original blind seal preserves 127 files; the Phase Five checkpoint preserves 57 files verified against unchanged artifacts or historical commit a085a5d4d99a329ed2ac3bc6a007045dffa5e969. Historical scores are not overwritten. Private PDFs, labels, raw responses, databases, weights and credentials remain outside Git.

## Resources and reproduction

Final 200-request monitoring: 635 samples over 1,305.66 seconds; maximum gap 2.255 seconds; GPU use up to 5,015 MiB; minimum reported available RAM 1 MiB. Prospective monitoring: 138 samples over 283.14 seconds; maximum gap 2.167 seconds; GPU use up to 5,162 MiB; minimum available RAM 107 MiB. These are sampled host observations, not process allocations or a memory safety guarantee. Resource pressure remains material. Interrupted older records are not claimed as continuous final-run coverage. No CPU-only or second-machine certification was performed.

Software checks: `python -m pytest -q`. Added regression module: `tests/test_phase6_accuracy.py`. Helpers: `evals/pdf_phase6_accuracy`; live evaluation requires private datasets, preserved corpus and configured model. The server runs with `python -m evals.pdf_phase6_accuracy.serve` on loopback port 9831. Invoke the prospective helper as a module. Existing evidence paths cannot be reused for a new score.

Final evidence is under `data/local_debug/phase6_accuracy`: attempt04, prospective04, controls/attempt05, safety_controls/attempt04, resources_attempt04 and historical_integrity.json. Software transcript: phase6_software_final06.log. Integrity success proves preservation, not accuracy acceptance.

Further work should address structured table quantities, chart semantics, paragraph/antecedent coverage, figure captions and requested-part completion, followed by another frozen prospective evaluation. Phase Six is implemented and tested, but its acceptance remains failed; a showcase release is not justified by these results.
