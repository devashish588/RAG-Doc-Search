# Phase Seven: structured PDF evidence and accuracy recovery

Implementation and local evaluation are complete. **Accuracy acceptance failed;
showcase readiness remains unaccepted.** Final software verification passed 859
tests, but the new prospective evaluation earned 25/40 full-credit responses
(62.5%) and had one unrecovered calculation failure.

Runs were recorded on 3 December 2026; this report was finalized on 4 December
2026. The [implementation prompt](PHASE7_EVIDENCE_PROMPT.md) defines the phase.

## Task start and change boundary

TaskStartSnapshot: parent commit `6aff80f920c8952c87605938b2174f517d7069db`.
The initial working tree already contained untracked reports, private evaluation
helpers, unrelated files, and deleted index `.gitkeep` files. These are preserved.
Baseline verification: 821 passed, 302 warnings, 46.61 seconds.

Decision: code-change. Geometry and evidence selection required owner-level
repairs; documentation or prompt wording alone cannot preserve lost table roles,
caption pixels or truncated source statements. ArchitectureReviewRequired: yes,
limited to extraction → source metadata → generation → grounding boundaries.
The new evidence_structure and chart_evidence modules own deterministic structure;
existing inference and grounding owners retain transport and acceptance.
No new API endpoint or mandatory response field is introduced.

## Verification environment finding

The sandboxed test run hung in Windows asyncio's fallback socketpair `accept`,
before application logic. The same suite progressed and passed outside the
sandbox. No product socket workaround was added. The first updated suite had
one FileNotFoundError for a vanished pytest temporary directory; subsequent runs
use distinct versioned temporary directories. Failed transcripts are retained.

## Implemented behavior

- Table cells retain row/column identities, header paths, original geometry,
  merged owners and owner geometry. Blank and missing cells stay distinct.
  External headers retain the first data row. Header interpretation remains a
  geometric assumption rather than a semantic guarantee.
- Context selection prefers complete paragraphs/sentences and neighboring
  antecedents. Grounding catalogs retain complete passages under the byte bound.
- Unambiguous geometric caption bindings produce registered context crops.
  Explicit figure requests can select that figure's caption crop. Ambiguous
  neighboring captions are left unbound.
- Bounded percent(original_rate) uses the definitional 1/100 scale only for a
  printed percentage. Original operand spans, source contexts and table-cell
  candidates are recorded. Generated table/row identifiers cannot supply inputs.
  One bounded dimensional rule derives joules from source newtons times metres;
  absent, conflicting and mixed units are not converted by that rule.
  Repeated numeric occurrences are grouped by source context while preserving
  every original span. Model prompts retain operand roles and literal proofs;
  duplicate audit paths, quotation copies and other provenance metadata stay
  in the response rather than consuming the model's input budget.
- Numeric chart comparisons use complete structured observations, an explicit
  query plan, deterministic comparison and a separate reread. Conflicting cell
  values, missing values, duplicate labels, unsupported plans and extra answer
  categories are rejected. Matching model readings still do not prove pixel truth.
  A two-step planner first chooses the operation, then constrains its parameters
  with an operation-specific schema. A selected category must occur in the
  question; a forced label enum cannot substitute a different year or group.
- Semantic verdicts must account for every required question slot and identify
  the claims answering it. Missing protocol fields fail closed. Explicit clauses
  and named subjects receive separate slots; the full question remains required.
  This is a necessary coverage check, not a general language-completeness proof.

## Reproduction

Run from the repository root with the project virtual environment. On the
observed Windows sandbox, HTTP/TestClient verification needs working loopback
socket permissions.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.prepare
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.controls --label NEW_LABEL
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.serve
# In another process, after the server is ready:
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.driver --label NEW_LABEL
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.run freeze --label NEW_PROSPECTIVE_LABEL
# Author and source-verify cases only after freezing, then:
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.run evaluate --label NEW_PROSPECTIVE_LABEL --split prospective
.\.venv\Scripts\python.exe -m evals.pdf_phase7_evidence.audit --label NEW_PROSPECTIVE_LABEL --split prospective
```

Preparation requires the preserved private five-PDF corpus and refuses to
overwrite an existing Phase Seven runtime. Evaluation requires loopback Ollama
qwen3-vl:4b-instruct at port 11435 and serves the app on port 9837. Run labels
must be new: interrupted prospective attempts cannot be silently restarted.
Private PDFs, labels, raw outputs, indexes and weights remain outside publication.

## Software and live controls

The final complete suite passed **859 tests**, with 302 dependency warnings, in
48.72 seconds (`phase7_software_typed.log`). The baseline was 821 tests. Thirty-eight
new regression cases cover source spans, merged cells, external headers, missing
geometry, caption crops, percentage arithmetic, quantity bindings, requested
parts, chart comparisons and their generation/verification boundaries. Existing
model fixtures were updated to implement the stricter requested-part protocol.

Final live controls (`controls/attempt06`) passed 12/12 native cases, 12/12
adversarial cases and 5/5 synthetic generation cases. These are controlled
fixtures, not a certification of arbitrary PDF accuracy. The single-category
series comparison passed after the planner's parameter contract was enforced.

## Corpus, freezing and evaluation method

All five unchanged private PDFs were freshly extracted and indexed in the
separate `data/local_debug/phase7_evidence/runtime` directory: **188 pages, 763
chunks and 97 tables**. Earlier databases and reports were preserved. OCR cache
results were reused; 147 question-independent visual search hints were reused
only after their original full-page PNG hashes matched the new renders. Table
rows, normalized source text and both indexes were regenerated. Hint reuse does
not establish semantic image correctness.

Final local inference used loopback Ollama, `qwen3-vl:4b-instruct`, context 8192,
temperature 0, seed 42, 37 GPU layers and batch size 16. Source/configuration,
corpus hashes, model digest, runtime version and dependencies are recorded in
`prospective02/freeze.json`. No cloud inference fallback was used.

The full 60-question development set and 40 previously exposed questions were
run in filtered and combined scopes. The final source was frozen while these
diagnostics ran; no later source tuning followed. Twenty prospective questions,
four per PDF, were then authored after that freeze and checked against original
page renders before any prospective request. Exact normalized duplicates were
checked against 185 earlier questions, including withdrawn sets. Topics, pages
and some component facts overlap. The same assistant authored and graded the
questions on the same PDFs: **this is not an external blind benchmark**.

The prospective set ran once per scope. Forty responses represent twenty
correlated questions, not forty independent samples. Grading checked requested
facts and supporting evidence; an answered status or a matching source hash did
not earn credit. Partial answers received no full credit. Equivalent mathematical
representations were accepted, including unsimplified ratios; explicit requested
explanations still had to be present. Copied equation fragments remain a
presentation limitation and were not treated as independently verified derivations.

## Accuracy and reliability results

| Evaluation | Questions / responses | Full credit | Partial | False abstentions | Wrong / unsupported | Runtime failures | Median / p95 seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 60 / 120 | 110 (91.7%) | 0 | 5 | 3 | 2 | 6.508 / 13.578 |
| Previously exposed | 40 / 80 | 54 (67.5%) | 2 | 20 | 4 | 0 | 6.657 / 11.766 |
| New prospective | 20 / 40 | 25 (62.5%) | 1 | 13 | 0 observed | 1 | 7.024 / 11.828 |

Development full credit was 56/60 filtered and 54/60 combined; exposed full credit
was 27/40 in each scope. Prospective full credit was 13/20 filtered and 12/20
combined. The original Phase Five blind score (44/80, 55%) and Phase Six scores
remain unchanged. Different prospective question sets do not establish a general
accuracy improvement or regression. Passing controls did not close the accuracy gap.

The prospective gate required at least 90% full credit, zero unsupported
assertions and zero unrecovered runtime failures. **Accuracy and reliability
failed.** No unsupported assertion was observed in the new set, but seven
wrong/unsupported responses remain in the development and exposed diagnostics.

## Every non-full-credit prospective case

| Case | Filtered | Combined | Observed cause / required follow-up |
| --- | --- | --- | --- |
| v05, construction parameters | Full | Partial | Combined output flattens diagram labels and numbers without explicitly binding base PQ to 5.5 cm and angle P to 50 degrees. Preserve relation-bearing units. |
| v10, power quotient | Runtime failure | False abstention | The filtered draft and bounded repair retain `7^5 / 7^3`, rejected as unsupported arithmetic. Normalize mathematical notation safely before the bounded evaluator; do not execute model code. |
| v12, juice difference | False abstention | False abstention | Both relevant rows are retrieved, but the selected proof contains Sunday without Saturday, and no difference is returned. Natural-language arithmetic routing and operand-proof coverage remain incomplete. |
| v13, passbook balance | False abstention | False abstention | The typed row contains the balance, but selected evidence loses/discards the column role. The bilingual row is 406 characters, exceeding the 350-character answer-unit limit. Cell-level factual proofs must retain row identity. |
| v14, partnership profit | False abstention | False abstention | The worked profit is retrieved, but assembly selects updated capital instead. Preserve quantity roles and select the requested field. |
| v15, account comparison | False abstention | False abstention | Both account passages are retrieved; selected proofs omit the recurring-versus-savings comparison. Requested-part tracking rejects the answer but does not recover the missing part. |
| v19, segment-velocity ratio | False abstention | False abstention | `60 / 40` is computed, but the selected proof fails to bind 40 to segment CD. The explicit CD passage is present in retrieval. Protect subject/segment roles as well as numeric values. |
| v20, conductor diagram labels | False abstention | False abstention | Only page 3's unrelated image is attached, although the required page 12 text is retrieved. Image selection must follow the requested subject before applying its one-image limit. |

All other prospective responses received full credit. Original source review
confirmed the missing facts; abstentions on these answerable questions were
counted as failures rather than credited as safe successes.

## Development and exposed failures

- Development `i01` in both scopes mixes the Base 2 label of one diagram with
  the separate 5-to-the-fourth example. Combined `d47` gives the correct computed
  number but attaches a description of a different power. Original page-image
  inspection confirms the examples are distinct. Literal provenance does not
  preserve mathematical subject binding.
- Development `i02` and `d53` abstain in both scopes; `w03` additionally abstains
  in combined scope. `d49` exceeds the generation output budget in both scopes.
- Exposed `h15` returns the wrong pea-pod row in both scopes. `h36` gives the
  figure label 1.5 as an unstated tree age in both scopes. Caption cropping and
  agreement between visual reads cannot establish that a label is a measurement.
- Exposed `h16`, `h22`–`h27`, and `h30`–`h32` falsely abstain in both scopes.
  They cover table lookup, geometry, visual relations/counting and multi-part
  reasoning. `h33` supplies the mean but omits the requested explanation of
  fifty observations versus seven score categories, receiving partial credit.

Geometric header/caption assumptions, incomplete native equation/tally rendering,
short answer-unit limits, incomplete arithmetic intent detection and model
semantic errors remain material limitations. The new prospective extremum answer
used the existing visual route; structured chart behavior was exercised by the
native controls and exposed wheat-graph diagnostics. No universal chart, figure,
unit-conversion or PDF-generalization claim is justified.

## Provenance, preservation and resources

All 240 final HTTP responses completed quote/span, source-filter, image-byte and
operand-span audits with **zero provenance mismatches**: 189 quotation checks,
28 image checks and 63 operand-binding checks. These checks did not prevent the
semantic errors above. Each response set has a separate source-based content
review and immutable response hashes. Final preservation verification matched
3,922 historical JSON/PDF/PNG files against the pre-ingestion seal.

The final 200-request diagnostic monitor recorded 672 samples over 1,382.17
seconds, maximum gap 2.172 seconds, GPU use up to 5,370 MiB and minimum available
host RAM 14 MiB. Prospective monitoring recorded 147 samples over 302.03 seconds,
maximum gap 2.178 seconds, GPU use up to 4,800 MiB and minimum available RAM 42
MiB. These are sampled host observations, not process allocations or a memory
safety guarantee. No CPU-only or second-machine certification was performed.

Preliminary diagnostic attempts 01/02/03 and native control attempts 01–05 retain
their failures and interruptions. Prompt-budget repairs removed duplicate audit
metadata; repeated inputs were grouped without dropping original spans. A
prompt-only chart parameter constraint was replaced by the typed two-step plan.
Some preliminary final requests failed during deliberate server reloads and are
not counted as final acceptance measurements. The first prospective freeze was
withdrawn before a cases file or any prospective request existed; its withdrawal
record reports zero requests. `prospective02` was neither tuned on nor rerun.

Evidence root: `data/local_debug/phase7_evidence`. Final records include
`final_summary.json`, `attempt04`, `controls/attempt06`, `prospective02`, both
resource directories, source snapshots and `historical_integrity_final.json`.
Private PDFs, labels, raw responses, images, databases, weights and credentials
remain excluded from publication.

Work remains on the existing `codex/phase-6-accuracy` branch for review. No branch,
worktree, release or deployment was created. No commit was made because accuracy
acceptance failed; unrelated pre-existing working-tree changes were preserved.
