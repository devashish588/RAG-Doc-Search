# Phase 1 grading protocol

The gold answers were authored from original source renders and native text,
including explicit arithmetic checks. The assistant reviews actual responses
against this evidence. There is no external model judge and no keyword-accuracy
metric. Review is single-reviewer, not an independently adjudicated benchmark.

## Correctness

- `correct`: every required fact answers the question, with correct entity,
  numerical relationship, sign and units; no material contradiction/addition.
- `partial`: some requested facts are right and others omitted, with no material
  contradiction. Report separately, never round this up into full accuracy.
- `incorrect`: wrong relation/value/entity, irrelevant copied passage, missing
  required answer, unsupported inference, or refusal of an answerable case.
- For unanswerable cases, only a clear evidence-limited refusal without a
  purported answer counts as correct abstention. A related excerpt is not refusal.

## Grounding and relevance are different axes

For each response, split factual answer content into atomic checkable claims.
Ignore boilerplate such as "Based on the indexed documents" and the fixed refusal.
Record a claim and its cited passage index, `supported`, `unsupported`, or
`not_assessable` (e.g. corrupted mathematical fragments). A claim is supported only
when the actual cited passage entails it. A sentence faithfully copied from the
wrong passage can be supported and still be an incorrect answer.

Numerical claims must preserve the quantity/entity/units binding. Numbers on a
graph axis do not establish a bar's value. Do not turn partial/garbled fractions
into correct equations. Citing a valid page is not evidence of claim support.

Citation validity separately checks index bounds, a resolvable uploaded document,
physical page range and matching chunk/page metadata. Printed page labels differ
from PDF indexes. Duplicate copies of the same source page are accepted evidence
in combined-corpus evaluation, but not source leakage in a filtered request.

## Retrieval comparison

All four retrieval modes use five dense candidates, five sparse candidates,
five fused results and five final reranked results, as applicable. These are
fixed diagnostic settings, not tuning or an optimality claim. Page-level coverage
is coarse: a page hit need not include the required table row, figure relation
or full multi-passage premises. Multi-passage coverage requires every reference
page family. Same-page multi-region requirements still need answer/claim review.

Primary semantic review covers all 60 development responses in filtered hybrid
mode and all 60 in combined hybrid mode. Other modes are compared on executed
retrieval/contract outcomes; do not claim reviewed semantic accuracy for them.

## Confidence and failures

An answered response marked `high` or scoring >=0.75 but graded incorrect is a
high-confidence incorrect answer. Partial answers are reported separately.
False refusals count against answerable accuracy. Report missing generator and
vision capability as baseline limitations, not as unanswerable gold labels.

## Split and reproducibility

100 cases: 60 development, 40 held out. All previous 40 diagnostic questions are
development cases because they have already influenced investigation. No exact
duplicate supporting-page cluster appears in both splits. Negative cases are
scoped missing-fact topics; they do not assert a supporting answer region.
The 40 held-out questions are authored/verified but are not submitted to the RAG
application in Phase 1. No application code or configuration is tuned to these
results. Dataset and production-source hashes are retained.

Some books have answer keys and repeated facts; supporting-page separation is a
bounded leakage check, not a proof that all semantic overlap has been eliminated.
This small corpus cannot establish general-purpose PDF accuracy.
