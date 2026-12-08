# Phase 6 Release Checklist

## Phase 6 — Cross-Encoder Reranking after Hybrid RRF

- [x] **Phase 6 implementation committed** (`backend/reranker.py`, `backend/api_v1.py`, `backend/settings.py`, `backend/retrieval_hybrid.py`)
- [x] **Tag `v1.6-reranker` present and on remote** — local == remote == `e9b4ba58ed0d390b3836ea23cdb065baa8a57dba`
- [x] **Frozen eval reproduces** — Hybrid R@1=0.82 / MRR=0.9033; TinyBERT R@1=0.90 / MRR=0.95; (MiniLM alt R@1=0.94 / MRR=0.97, not default)
- [x] **Unit tests pass** — `pytest` 171 passed, 0 failed
- [x] **API smoke (TestClient) all pass** — `/health`, `/docs`, `/v1/ask` (4 modes), trace keys, provenance, failure fallback, legacy `/documents` + `/search`
- [x] **Empty-corpus handled** — `status="insufficient_context"`, all traces empty
- [x] **Frontend wired** — `frontend/index.html` + `frontend/app.js` call `/v1/ask`, mode selector (dense/hybrid/hybrid_rerank), `top_k_final`, citation + trace render
- [x] **Dependencies pinned** — `flashrank==0.2.10` in `requirements.txt`; `psutil` in `requirements-dev.txt`
- [x] **Reranker config safe defaults** — default model `ms-marco-TinyBERT-L-2-v2`, `RERANKER_ENABLED=False`, `retrieval_mode="dense"`
- [x] **Reranker fallback verified** — broken model → `reranker_status="failed"`, RRF candidates preserved, no crash
- [x] **Security check** — no hardcoded secrets; `OPENROUTER_API_KEY` from `os.getenv`; `.env` git-ignored
- [x] **`/v1/ask` OpenAPI documented** — schema, examples, modes
- [ ] **Render free 512 MB STARTER plan insufficient** — TinyBERT peak ~786 MB, MiniLM ~1143 MB; documented, needs TinyBERT default + ≥1 GB plan (see `evals/reranker_report.md`). Free 512 MB will OOM.

## Post-tag correction (not under `v1.6-reranker`)
- [x] `evals/run_reranker_evaluation.py` `setup_corpus()` fixed: passed `filename=file_path` (a `Path`) to `ingest_document`, which set chunk `source` to a `WindowsPath` and broke fresh Chroma ingest (chroma rejects `Path` metadata). Changed to `filename=file_path.name` (str). Production `/v1/upload` path was already correct (passes `name` str). Frozen eval now runs against fresh ingest and reproduces exactly.
