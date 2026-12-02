# Local PDF inference: Phase Four

This branch adds PDF layout/OCR extraction, table-row preservation, persistent source provenance, local text/vision inference, and regression tests.

## Status

The final software suite passed 750 tests. Phase Four exercised 60 development questions with source filters and across the combined corpus: all 120 responses passed content review and source/image provenance checks, with 50 supported answers and 10 appropriate abstentions per mode. Twelve real-model controls, 24 retrieval restart checks and checker outage/recovery also passed. See the [grounding report](PHASE4_GROUNDING_REPORT.md) for the repaired failures and evidence limits. Historical Phase Three reports retain their original failures.

Local factual answers now use exact source excerpts, checked calculations or a narrow quoted naming rule. Visual answers undergo a blind reread of original pixels. Unchecked drafts are withheld. Model support is labeled as model judgment, and local responses return no confidence or semantic-grounding score. The 40 held-out questions remain unopened and unexecuted; these development results do not certify arbitrary PDFs or production readiness.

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

Copy .env.example to .env and set LOCAL_INFERENCE_ENABLED=true, LOCAL_INFERENCE_URL=http://127.0.0.1:11435 and LOCAL_INFERENCE_MODEL=qwen3-vl:4b-instruct. Keep LOCAL_GROUNDING_ENABLED=true. The tested memory profile uses LOCAL_INFERENCE_BATCH_SIZE=64 and LOCAL_INFERENCE_GPU_LAYERS=32 with context 8192; generation and verification share it. DENSE_FETCH_K defaults to 128 after a reproduced recall failure with 20 candidates. Explicit overrides are supported; GPU layers 0 selects CPU but full CPU performance has not been accepted. Then start the app:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 9829
```

Upload PDFs through the local application. The recorded machine used a 6 GB RTX 3060 Laptop GPU, CUDA 12 backend and memory-mapped weights; hardware/runtime compatibility must be checked on a different machine. The model must perform a successful request: a healthy tags endpoint alone is not proof of inference.

## Validation and excluded local data

Run the portable software suite with `python -m pytest -q`; pytest.ini restricts discovery to tests/. Executable corpus probes under evals/ run separately. The evals/pdf_phase1 through pdf_phase4 helpers reference machine-local corpus paths, frozen evaluation data and recorded artifacts. Those files are intentionally excluded from this publication, so corpus replay/seal validation requires the original local workspace. Phase Four's local seal check is `python evals/pdf_phase4/validate.py --current`. Some historical reports contain absolute local evidence links; those are execution records, not hosted GitHub assets.

No PDFs, question datasets (including held-out labels), model weights, OCR caches, databases, credentials or runtime identity files are included. Historical reports and helpers are retained to describe the work; unsuccessful intermediate attempts remain local. The 40 held-out questions have not been executed.

Next acceptance work is [Phase Five integration and showcase testing](PHASE5_LOCAL_PDF_PROMPT.md): fresh uploads, lifecycle/failure paths, clearer excerpts and full held-out acceptance after a freeze. Current image requests can take about a minute and system RAM can be tight. Performance and resource acceptance remain open; a responsive tags endpoint is never treated as evidence of successful generation.
