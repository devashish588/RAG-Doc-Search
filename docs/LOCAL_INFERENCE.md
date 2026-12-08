# Local PDF inference: Phase Six

This branch adds PDF layout/OCR extraction, table-row preservation, persistent source provenance, local text/vision inference, and regression tests.

## Status

Phase Six software passed 821 tests. Exposed-question accuracy is 72.5%; new prospective accuracy is 65%, including incorrect answers and runtime failures. Accuracy acceptance remains failed. See the [accuracy report](PHASE6_ACCURACY_REPORT.md) and [implementation prompt](PHASE6_ACCURACY_PROMPT.md).

Phase Five freshly ingested all five PDFs: 188 pages, 745 chunks, 97 tables and 147 visual search hints. Its original blind evaluation scored 44/80 (55%) and failed acceptance. See the [integration report](PHASE5_INTEGRATION_REPORT.md) for repairs, independent controls and separately labeled known-question diagnostics. Historical reports retain their original results.

Local factual answers use exact source excerpts, checked calculations or a narrow quoted naming rule. Visual answers undergo a separate reread of original pixels. Unchecked drafts are withheld. Model support is labeled as model judgment, and local responses return no confidence or semantic-grounding score. Model checks can still accept wrong evidence or reject correct evidence; these results do not certify arbitrary PDFs or production readiness.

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

Use `./scripts/run_local.ps1` for the isolated local showcase profile (37 GPU layers, batch 16, context 8192). Generation and verification share that profile. DENSE_FETCH_K defaults to 128 after a reproduced recall failure with 20 candidates. The conservative library defaults remain 32 GPU layers and batch 64. GPU layers 0 selects CPU, whose full performance has not been accepted. For manual configuration, copy .env.example to .env, enable LOCAL_INFERENCE_ENABLED and LOCAL_GROUNDING_ENABLED, and set the local URL/model above. Then start the app:

```powershell
./scripts/run_local.ps1
```

Upload PDFs through the local application. The recorded machine used a 6 GB RTX 3060 Laptop GPU, CUDA 12 backend and memory-mapped weights; hardware/runtime compatibility must be checked on a different machine. The model must perform a successful request: a healthy tags endpoint alone is not proof of inference.

## Validation and excluded local data

Run the portable software suite with `python -m pytest -q`; pytest.ini restricts discovery to tests/. Executable corpus probes under evals/ run separately and require machine-local corpus paths, frozen evaluation data and recorded artifacts. These are intentionally excluded from publication. Use `python evals/pdf_phase5/history.py` for earlier historical integrity checks; Phase Four's `--current` check belongs to its historical source, not the modified branch. Some historical reports contain absolute local evidence links; those are execution records, not hosted GitHub assets.

No PDFs, question datasets (including original held-out labels), model weights, OCR caches, databases, credentials or runtime identity files are included. Historical reports and helpers are retained to describe the work; unsuccessful intermediate attempts remain local. Original blind responses are sealed and never replaced by tuned results.

The [showcase guide](PHASE5_SHOWCASE_GUIDE.md) explains setup and demonstrations. Further acceptance requires a newly frozen, genuinely unseen evaluation after remediation. Previously exposed questions provide regression diagnostics only. System RAM can be tight; a responsive tags endpoint is never treated as evidence of successful generation.
