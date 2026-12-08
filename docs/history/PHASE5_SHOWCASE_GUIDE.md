# Local PDF showcase

Acceptance status: the original blind evaluation scored 55% and failed the showcase gate. The steps below demonstrate tested features; they do not certify general answer accuracy. See the [integration report](PHASE5_INTEGRATION_REPORT.md) for remaining failures and post-fix diagnostics.

The app keeps uploaded PDFs, extracted images and indexes on this machine. Local inference uses a loopback Ollama endpoint and has no external answer-provider fallback. The first installation of Python packages and model weights requires their normal download sources; document-bearing model requests use loopback only.

## Setup on Windows

Use Python 3.12 and create `.venv`. For the recorded Windows environment, install `requirements-local-windows.lock.txt`; `requirements.txt` remains the general project dependency specification. The package lock records installed versions from the tested environment; a clean-room reinstall on a second machine was not performed. Install the tested Ollama runtime described in [local inference setup](LOCAL_INFERENCE.md). Start it in a separate PowerShell terminal:

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_NO_CLOUD = '1'
ollama serve
```

Install the model once from another terminal:

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11435'
ollama pull qwen3-vl:4b-instruct
```

Then run `./scripts/run_local.ps1` from the project folder and open `http://127.0.0.1:9831`. The script uses persistent isolated showcase storage, enables grounding and clears external answer-provider keys. It does not stop another server occupying the port.

The default script profile is specific to the tested 6 GB RTX 3060 Laptop machine: 37 GPU layers and batch size 16. The library's conservative defaults remain 32 layers and batch size 64. Use `-GpuLayers 32 -BatchSize 64` to select that profile; it can make image requests much slower because the image encoder runs on the CPU. Other hardware needs its own performance validation. Model availability in the header is not proof of successful inference.

Upload PDFs and wait for each document to finish. Image-search preparation is part of indexing, after extraction and embedding. Duplicate content returns a conflict even under a different filename. Unlock password-protected PDFs before upload. Unsupported/corrupt/blank documents show explicit failures. Deletion becomes available after indexing ends and removes searchable indexes and visual hints. During extraction the app releases an idle project model to reduce RAM pressure; active calls are not interrupted by that operation.

The interface defaults to the tested hybrid retrieval mode and five results. Larger retrieval pools remain available, but local draft generation uses at most five passages with an explicit input budget; all retrieved passages remain inspectable and available to the separately bounded checker. An unusually large Unicode question can exhaust that budget and is withheld with an instruction to shorten it. Model abstention explanations are diagnostics; the displayed abstention is a fixed message so an unchecked explanation cannot introduce a fact.

## Short demonstration

1. Upload the five supplied PDFs. Show progress and the final chunk/image-search status. Select the science mini book and ask, “Why can dodder or cuscuta not perform photosynthesis?” Open the source quote and physical page.
2. Select the performance checker and ask, “In row i of Practice Set 26, what is the Index column value?” Check the actual row and Index field, not just the heading.
3. Select the mathematics textbook and ask, “According to the graph, how many quintals of wheat did Vijay produce in 2012?” Show the original graph crop.
4. Select the worst-cases science PDF and ask, “In figure 7.2, how many minutes are marked for segment BC?” Show the original diagram. Then ask which animal is grazing in figure 7.1 and show the selected cow crop.
5. Ask a deliberately missing fact, such as the school telephone number. Show the abstention. Demonstrate a duplicate upload without creating another index entry.
6. Restart the app with the same `-DataDir` and show that documents and evidence persist. A model outage must withhold an unchecked answer; restore the model before continuing.

Model-checked support is not an independent proof or a numerical confidence estimate. Exact source quotes, deterministic premises and original image proofs are visible for review. The report must state actual held-out and latency results separately from these development examples.

## Verification

Run `python -m pytest -q`; Node is needed for the frontend contract test. Live PDF/model/browser evaluations and private evidence seals require the original local workspace and supplied files. They are separate from the portable software suite. See `docs/PHASE5_PLAN.md` for the acceptance criteria and the final Phase Five report for measured results and uncovered limits.
