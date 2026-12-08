# Phase Five execution plan

Implement the [approved prompt](PHASE5_LOCAL_PDF_PROMPT.md). Earlier phase seals and original PDFs remain immutable. All uploads, development, browser checks and evaluations are performed by the assistant.

1. Validate Phase Four; record starting Git state. Start a new runtime on loopback port 9831 with empty storage. Upload five original PDFs through the actual API and record progress, extraction coverage and file hashes.
2. Reproduce lifecycle and presentation failures. Repair at their owners with regression tests. Exercise invalid, corrupt, password-protected, empty and scanned PDFs; duplicates; source filters; deletion and restart persistence. Use separate synthetic documents for destructive tests.
3. Profile image/text inference and memory. Improve resource use without weakening source proofs. Targets on this machine: no unrecovered inference failures in acceptance runs, median request under 15 seconds and p95 under 60 seconds. Record cold-start separately and sample resources; do not infer memory safety from one successful call.
4. Run full software tests, development responses and desktop browser checks against the fresh corpus. Freeze source, dependencies, model, corpus, configuration and acceptance criteria before accessing held-out labels.
5. Execute the frozen 40 held-out questions once in each scope. Keep all original responses; manually review facts, completeness and evidence independently of provenance checks. Target at least 90% fully correct supported/appropriate-abstention responses overall and no unsupported factual assertions. Report actual misses and do not tune on these labels. Failure of a gate means showcase acceptance remains open even when verified repairs are published.
6. Deliver setup/demo instructions, detailed coverage and limitations, sealed evidence and a scoped GitHub push. Never publish PDFs, question labels, databases, model weights or credentials.
