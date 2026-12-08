# Phase Eight: accuracy recovery on the four smaller PDFs

Implementation and evaluation are complete. **Accuracy acceptance failed;
release readiness remains unaccepted.** The new prospective set earned
24/32 full-credit responses (75%), below the required 90%, with two accepted
wrong visual answers. Software verification passed 887 tests and all 33 local
controls. Runs were recorded on 4 December 2026. The
[implementation prompt](PHASE8_FOUR_PDF_PROMPT.md) defines this phase.
Answer-accuracy acceptance is recorded separately from software verification.

## Scope and preservation

The user requested leaving the mathematics book with the highest page count
out of this work. `7th class Mathematics.pdf` (116 pages, document ID
`d9102028813747deb7a179c93e82f361`) is excluded from Phase Eight ingestion,
retrieval and evaluation. Its original file and the earlier five-document
runtime and evaluation records are preserved. No accuracy claim for that book
is made in this phase.

The new private runtime contains only:

| Document | Pages |
| --- | ---: |
| 7th class General Science Mini Book.pdf | 21 |
| 7th class Mathematics Mini Book.pdf | 27 |
| 7th class Mathematics Performace Checker.pdf | 12 |
| worst cases, 7th science.pdf | 12 |
| Total | 72 |

Fresh ingestion indexed 295 chunks in both dense and sparse indexes. The
registry and both indexes contain exactly these four document IDs; uploads
contain exactly four PDFs. The 58 retained visual hints refer only to those
documents. Hints were reused only after checking identical full-page image
hashes, with native text and paths updated for the fresh extraction. Historical
OCR cache entries were reused only for the retained documents' original OCR
regions. The final runtime contains 386 such entries. Preparation and server startup both enforce
the scope. The response auditor also rejects any retrieved source outside it.

Private evidence is under `data/local_debug/phase8_four_pdf/`. A task-start
source snapshot preserves the previous uncommitted implementation, parent
commit `6aff80f920c8952c87605938b2174f517d7069db`, and document selection.
Existing unrelated working-tree changes are preserved.

An initial preparation copied 937 historical OCR entries, including 551 entries
unused by the four retained books. This was caught before prospective execution.
Those unused copies were archived outside the final runtime for the interrupted
record, and preparation now selects only cache keys from retained documents'
original completed OCR regions. Two isolation regressions cover exclusion and
rejection of an asset outside its retained document. The first diagnostic run
and its unexecuted prospective set are marked interrupted/superseded. A new
runtime freeze and freshly authored questions are used for the final run.
The eight Phase Seven helper files still match the task-start snapshot.

## Implemented behavior

- Model-generated calculator expressions translate caret exponentiation and
  Unicode minus, multiplication and division symbols before the existing
  bounded AST evaluation. Raw and normalized expressions are recorded. The
  public calculator still rejects executable code and unsupported operators.
- Natural-language “how many/much more/less/fewer” questions can use bounded
  arithmetic. Formula questions and base/index definitions keep their factual
  routing. Chart extrema include greatest, largest and smallest.
- Native extraction preserves block breaks. Answer units and equation windows
  respect blank paragraph boundaries, reducing attachment of diagram labels
  to a following example.
- Long table rows expose contiguous original field spans that fit the claim
  bound, retaining key-to-value evidence without manufacturing cells.
  Repeated answer IDs no longer consume the claim budget multiple times.
- Candidate source images are ranked by query-word overlap weighted by rarity
  within the retrieved results before applying the attachment limit. Original
  context indexes and image hashes remain attached to their actual source.
- A numeric figure identifier alone cannot justify a physical quantity in the
  visual reread path; an additional source occurrence with a physical unit is
  required. This conservative check is not a general proof of visual truth.
- Draft answer and expression lengths are bounded in the generation schema.

Source filters, physical-page provenance, exact quotation attestation, bounded
arithmetic, visible inference failures and abstention remain in place. Model
semantic verdicts and agreement between two visual readings remain fallible.
No PDF answers or evaluation case IDs are embedded in application code.

## Software and live controls

Full verification: **887 passed, 302 warnings, 56.94 seconds**. The 29 Phase Eight
tests cover cache isolation, notation safety, one-attempt normalization, routing, paragraph and
table evidence, duplicate selections, image ranking and figure-number rejection.
An older test expected Unicode multiplication to require a repair generation;
it was replaced by an integration test proving successful first-draft handling.
The first full run's obsolete expectation and its failure log are retained.

Live controls after restoring the workspace-private local service:

| Group | Passed / total |
| --- | ---: |
| Established native controls | 12 / 12 |
| Adversarial grounding controls | 12 / 12 |
| Synthetic generation controls | 5 / 5 |
| New Phase Eight controls | 4 / 4 |
| Total | 33 / 33 |

The new controls exercise caret arithmetic, an implicit difference, a definition
following an unrelated diagram block, and a key/value near the end of a long
table row. Attempt 01 encountered connection refusal because the local model
service was stopped. That failed attempt is preserved. The already installed
workspace-private Ollama service was restarted with cloud access disabled;
attempt 02 passed. No model was downloaded.
The live controls' recorded backend hashes match the final application code.
On this Windows environment,
localhost/TestClient tests require execution outside the restricted sandbox.

## Evaluation protocol

Exposed diagnostics retain original document scope numbers 1, 2, 3 and 5.
Scope 4 is removed, including in combined-corpus requests. They comprise 50
development questions, 15 previously exposed questions and 16 questions from
Phase Seven's now-exposed prospective set, each in filtered and combined scopes.
These are diagnostics, not a new blind benchmark.

The final implementation, configuration and four-book source corpus were frozen
at 08:19:55 UTC before authoring a new 16-question set at 08:21:02 UTC. Four
questions per retained document include compound facts, table relations,
implicit subtraction, geometry, mathematical notation and two intentionally
unanswerable requests. Expected answers were checked against the original
retained PDFs and rendered physical pages. Questions and source-review hashes
are preserved privately. Each scope executes once; interrupted attempts cannot
silently restart. Response statuses and provenance checks do not determine
semantic credit: content is reviewed separately against the source and rubric.

This is same-assistant prospective evaluation on the same PDFs with related
concepts. It is not an independent external blind benchmark. The predeclared
gate is at least 90% full credit, zero unsupported assertions and zero
unrecovered runtime failures. Partial answers receive no full credit.

## Accuracy results

| Set | Filtered full credit | Combined full credit | Total | Unsupported responses | Inference/calculation failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development, exposed | 48/50 | 47/50 | 95/100 | 0 | 2 |
| Earlier known questions, exposed | 9/15 | 9/15 | 18/30 | 0 | 0 |
| Phase Seven questions, now exposed | 13/16 | 13/16 | 26/32 | 1 | 1 |
| New prospective questions | 12/16 | 12/16 | 24/32 (75%) | 2 | 0 |

The new set has four false abstentions, two wrong visual responses and two
partial answers across its two scopes. Of 28 answerable requests, 20 received
full credit; all four intentionally unanswerable requests were correctly
refused. A bare numeric answer is accepted when the question explicitly fixes
the requested unit, as with the literacy change in percentage points. Merely
mentioning the expected number without identifying its requested role is not
full credit. The per-response content reviews are bound to raw-response hashes.
No code was tuned or prospective request rerun after observing these results.

| Retained document | New-set full credit, both scopes |
| --- | ---: |
| General Science Mini Book | 8/8 |
| Mathematics Mini Book | 4/8 |
| Mathematics Performace Checker | 6/8 |
| worst cases, 7th science | 6/8 |

These small counts describe this set only. The excluded 116-page book and
other questions are not covered by them. The exposed sets are not pooled into
the prospective acceptance score.

## Every non-full-credit result

- Development: filtered `d53` and combined `d53` explain dodder feeding and frog
  swimming but omit skin breathing. Filtered `d55` and combined `m05` exceed
  generation output budgets. Combined `w02` refuses the answerable figure value.
- Earlier known questions, both scopes: `h06`, `h07`, `h24`, `h25` and `h34`
  falsely abstain on scientist naming/year, repulsion, water bending and cold
  adaptations. `h32` covers static charge in moist air but omits what happens
  to induced charge when the nearby charged object is removed.
- Phase Seven questions, both scopes: `v10` and `v11` falsely abstain on the
  printed power division and the boys' chart maximum. Filtered `v12` proposes
  the correct subtraction but cites only one operand's source, so attestation
  fails. Combined `v12` computes 27 correctly but adds malformed table claims:
  the day is labelled as a fruit field, and Orange/Apple are collapsed into
  one field with two values. The original rendered physical page 11 has
  distinct day and fruit columns. Under the no-unsupported-addition rubric,
  this response receives no full credit despite its correct final number.
- New questions, both scopes: `n05` and `n10` falsely abstain on length and
  temperature differences. Comparatives such as “longer” and “higher” are
  still missed by the arithmetic routing. `n07` returns 12:00 instead of the
  illustrated 3:00 and omits the requested 90-degree angle. Its proof refers
  to the correct original page 19 image: model reread agreement did not prevent
  the visual error. `n14` lists preliminary 1 and subsequent 2 m/s² but does
  not identify which belongs to 2 N; its cited excerpt omits that force relation.
  This is graded partial, rather than awarding credit for the presence of 2.

The correct responses still sometimes repeat overlapping passages or end with
an unfinished clause. For example, new `n15` includes both required causal
facts about induction and attraction, but ends mid-sentence. Its factual credit
does not imply satisfactory presentation. Duplicate-ID suppression does not
remove distinct overlapping excerpts.

## Provenance, latency and resources

All 194 responses underwent the source/filter/asset audit: **zero provenance
errors**, with 189 quote checks, 13 image-proof checks and 50 operand checks.
There was no excluded-source retrieval or source-filter leakage. These counts
are proof references checked, not distinct pages or independent semantic tests.
Three responses nevertheless contain incorrect or unfaithful answer material,
as listed above. Byte fidelity and matching rereads do not establish truth.
All HTTP requests returned 200; three application responses explicitly reported
inference/calculation failure. No GPU OOM recovery was recorded in their traces.

| Set | Filtered median / p95 seconds | Combined median / p95 seconds |
| --- | ---: | ---: |
| Development | 6.48 / 23.47 | 13.38 / 41.05 |
| Earlier known questions | 13.78 / 23.24 | 9.47 / 20.66 |
| Phase Seven questions | 16.74 / 37.53 | 15.02 / 32.00 |
| New prospective questions | 16.21 / 27.47 | 18.09 / 31.92 |

The local runtime was Ollama 0.40.19 with the already installed
`qwen3-vl:4b-instruct`, context 8192, temperature 0, seed 42, GPU layers 37 and
batch size 16. Exact model digest, installed dependencies, source snapshots,
configuration, corpus hashes and response records are retained privately.

| Sampled resource coverage | Diagnostics | New prospective |
| --- | ---: | ---: |
| Duration, seconds | 2213.33 | 564.09 |
| Samples | 1010 | 274 |
| Minimum system RAM available, MiB | 3 | 343 |
| Maximum GPU memory used, MiB | 4353 | 4353 |
| Minimum GPU memory free, MiB | 1642 | 1642 |
| Largest sampling gap, seconds | 125.87 | 2.28 |

Both samplers reached their end markers. **Diagnostic telemetry is incomplete
across the 125.87-second gap.** The low available-RAM readings show limited
system headroom, but these system-wide samples cannot attribute all usage or
latency to this application, establish per-process peaks, or rule out events
inside the gap. No continuous-coverage or memory-sufficiency claim is made.

After final integrity checks, the task-owned Phase Eight API was stopped and
its private model was unloaded. The private daemon and all evidence files are
preserved for later use. System RAM available after cleanup was 5482 MiB.

Remaining work is comparative arithmetic routing, explicit quantity/force
relations, complete multi-part coverage, output-budget recovery, table header
identity and reliable visual quantity reading. The present implementation
does not meet the declared accuracy gate. Earlier phase records and all failed
or superseded attempts are retained; no release commit or readiness approval
is implied.

## Reproduction

Run from the repository root with the project virtual environment. Preparation
requires the preserved private source corpus and task-start selection and
refuses to overwrite the new runtime. Local model port: 11435; application
port: 9838. Use a fresh label for every new execution.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.prepare
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.controls --label NEW_CONTROLS
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.serve
# After the server is ready, in another process:
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.driver --label NEW_DIAGNOSTICS
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.run freeze --label NEW_PROSPECTIVE
# Author and source-verify a new set after freezing, then execute it once:
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.run evaluate --label NEW_PROSPECTIVE --split prospective
.\.venv\Scripts\python.exe -m evals.pdf_phase8_four_pdf.audit --label NEW_PROSPECTIVE --split prospective
```

Private PDFs, model weights, questions, raw responses and indexes are ignored by
Git. Preserve failed attempts and the earlier phase's source snapshots and
results. No release-readiness claim follows merely from passing software tests.
