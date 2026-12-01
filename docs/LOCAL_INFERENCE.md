# Local PDF inference: Phase Three

This branch adds PDF layout/OCR extraction, table-row preservation, persistent source provenance, local text/vision inference, and regression tests.

## Status

The final local software suite passed 680 tests. The development run exercised 60 questions both with source filters and across the combined corpus. Required values/entities matched 50/50 and missing-information abstentions matched 10/10 in each mode. This does not certify full grounded-answer accuracy: unsupported additions and incomplete citations remain documented in [the continuation report](PHASE3_CONTINUATION_REPORT.md). Local responses therefore keep citations unverified and return no confidence/semantic-grounding score.

## Run locally

Install Python dependencies from requirements.txt and install the tested Ollama v0.40.19 runtime from its [official release](https://github.com/ollama/ollama/releases/tag/v0.40.19). Runtime binaries and model weights are not stored in Git.

In a separate PowerShell terminal, start your installed runtime on the project's loopback port:

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

In another terminal using the same OLLAMA_HOST, install the model:

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11435'
ollama pull qwen3-vl:4b-instruct
```

Copy .env.example to .env and set LOCAL_INFERENCE_ENABLED=true, LOCAL_INFERENCE_URL=http://127.0.0.1:11435 and LOCAL_INFERENCE_MODEL=qwen3-vl:4b-instruct. Then start the app:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 9829
```

Upload PDFs through the local application. The recorded machine used a 6 GB RTX 3060 Laptop GPU, CUDA 12 backend and memory-mapped weights; hardware/runtime compatibility must be checked on a different machine. The model must perform a successful request: a healthy tags endpoint alone is not proof of inference.

## Validation and excluded local data

Run the portable software suite with `python -m pytest tests -q`. The evals/pdf_phase1, pdf_phase2 and pdf_phase3 helpers reference machine-local corpus paths, frozen evaluation data and recorded artifacts. Those files are intentionally excluded from this publication, so corpus replay/seal validation requires the original local workspace. Some historical reports contain absolute local evidence links; those are execution records, not hosted GitHub assets.

No PDFs, question datasets (including held-out labels), model weights, OCR caches, databases, credentials or runtime identity files are included. Historical reports and helpers are retained to describe the work; unsuccessful intermediate attempts remain local. The 40 held-out questions have not been executed.

Next acceptance work: verify each claim against exact cited text/image regions, remove unsupported additions, cover all subjects with sufficient citations, prune irrelevant citations, then perform held-out and browser/failure-path acceptance.
