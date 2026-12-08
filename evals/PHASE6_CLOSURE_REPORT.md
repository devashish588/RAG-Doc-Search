# Phase 6 Final Closure Report

## Branch
`feature/phase-06-reranker` (tip `e9b4ba58ed0d390b3836ea23cdb065baa8a57dba`)

## Latest commit
`e9b4ba5` — chore: ignore `data/bm25_index/` (hygiene; deployable tip after frontend wiring + `flashrank` dependency)

## Tag
`v1.6-reranker` @ `e9b4ba58ed0d390b3836ea23cdb065baa8a57dba` — local **==** remote ✓ synced

## Tests
`pytest` → **171 passed, 0 failed** (incl. `tests/test_phase6_reranker.py` 17 tests: init, rerank, grace, fallback, provenance, latency, config validation).

## API smoke (TestClient, `evals/closure_verify_api.py`)
**ALL PASS** — `/health`, `/docs`, `/openapi.json` contains `/v1/ask`; 4 modes (`dense`/`hybrid`/`bm25`/`hybrid_rerank`) return 200 with `answer`/`citations`/`confidence`/`retrieval_trace`; trace keys present (`dense`/`bm25`/`rrf`/`reranker`); RRF>0, reranker>0, `final ≤ top_k`; provenance fields (`original_rrf_rank`, `original_rrf_score`, `reranker_score`, `final_rank`, dense/sparse flags) present; default mode → bm25/rrf/reranker traces empty, dense ran; legacy `/documents` + `/search` 200; failure fallback → `reranker_status="failed"`, RRF candidates retained.

## Frontend
`frontend/index.html` + `frontend/app.js` wired to `/v1/ask` with mode selector (dense / hybrid / hybrid_rerank), `top_k_final` input, citation list, and retrieval-trace render. `frontend/config.js` → `https://rag-doc-search-1.onrender.com`.

## Reranker
FlashRank 0.2.10 (ONNX, CPU, no `torch`). Default model **`ms-marco-TinyBERT-L-2-v2`** (data-driven choice). Cold init ~68 ms, warm rerank mean ~23 ms, peak RAM ~786 MB. `RERANKER_ENABLED=False`, `retrieval_mode="dense"` by default. MiniLM-L-12-v2 = higher-quality alt (R@1=0.94/MRR=0.97, 648 ms, 1143 MB peak) for larger infra.

## Evaluation (frozen 50-question dataset, unchanged)
- Hybrid RRF: R@1=0.82, MRR=0.9033 (quality baseline from Phase 5 correction)
- TinyBERT reranked: R@1=0.90, MRR=0.95, R@5/R@10=1.0
- MiniLM reranked (alt): R@1=0.94, MRR=0.97
- Provenance: 13 neutral rank changes, 37 unchanged across 50 queries
- Query-type: single-hop 0.93, exact-term 0.90, multi-hop 0.80 (regression vs Hybrid 1.00 — expected, see report), unanswerable 1.00, ambiguous 0.80
- Reproduced **exactly** on fresh ingest after eval-script fix.

## Resources (measured)
Baseline ~728 MB; TinyBERT peak ~786 MB; MiniLM peak ~1143 MB. ONNX-only (no `torch`/`sentence-transformers` loaded at runtime).

## Deployment
Render Blueprint `render.yaml`, plan `starter` (512 MB / CPU). **Free 512 MB is INSUFFICIENT** — TinyBERT needs ~786 MB, MiniLM ~1143 MB. Deployment requires TinyBERT default + a **≥1 GB (2 GB recommended)** instance. No runtime heavy deps load. Detail in `evals/reranker_report.md`.

## Constraints respected
- No new features, no Phase 7 generation changes, no reranker fine-tuning, no embedding/chunking algorithm change.
- Frozen golden dataset **unchanged**.
- No other phase tags modified.

## Blockers / findings
- **No Phase 6 code blocker.**
- **Found & fixed (post-tag):** `evals/run_reranker_evaluation.py` `setup_corpus()` passed a `Path` as `filename` → chunk `source` became a `WindowsPath` → Chroma ingest rejected it. Fixed to `filename=file_path.name` (str). Production `/v1/upload` was already correct. Frozen eval now runs against fresh ingest. This correction is **after** the `v1.6-reranker` tag (tag preserved per release rules); recommend folding into next tag.
- Multi-hop reranker regression (R@1 1.00 → 0.80) is an inherent reranker trade-off, documented; mitigated by `top_k_final` ≥ 5 and RRF candidate pool. Not a defect.

## Release Decision
**APPROVED FOR PHASE 7 — conditional on deployment plan.**
- Phase 6 code, tests, API, frontend wiring, and evaluation reproduction are complete and clean.
- **Condition:** deploy with default `ms-marco-TinyBERT-L-2-v2`, `RERANKER_ENABLED=False` default, and a Render instance **≥1 GB** (2 GB recommended). The current 512 MB free tier will OOM and is not viable.
