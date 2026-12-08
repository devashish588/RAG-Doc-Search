"""Phase 6 closure: live boot + API smoke + trace + fallback verification."""
import sys
from unittest.mock import patch
from fastapi.testclient import TestClient

import backend.main as m
from backend.reranker import CrossEncoderReranker
from evals.run_reranker_evaluation import setup_corpus, build_eval_bm25_index

# Populate the corpus in-process (same as the eval) so dense retrieval has data.
setup_corpus()
build_eval_bm25_index()

app = m.app
client = TestClient(app)

fails = []


def check(name, cond, extra=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        fails.append(name)


# --- Boot / health / docs / routes ---
h = client.get("/health")
check("GET /health", h.status_code == 200, str(h.json()))
d = client.get("/docs")
check("GET /docs", d.status_code == 200)
oa = client.get("/openapi.json").json()
paths = list(oa.get("paths", {}).keys())
check("/v1/ask route exists", "/v1/ask" in paths, str([p for p in paths if 'ask' in p]))
check("/search legacy route exists", "/search" in paths)
check("/upload legacy route exists", "/upload" in paths)
check("/documents legacy route exists", "/documents" in paths)

# --- Four modes ---
bodies = {
    "dense": {"question": "remote work policy", "retrieval_mode": "dense"},
    "sparse": {"question": "remote work policy", "retrieval_mode": "sparse"},
    "hybrid": {"question": "remote work policy", "retrieval_mode": "hybrid"},
    "hybrid_rerank": {"question": "remote work policy", "retrieval_mode": "hybrid_rerank", "top_k_final": 3},
}
traces = {}
for mode, body in bodies.items():
    r = client.post("/v1/ask", json=body)
    check(f"POST /v1/ask {mode}", r.status_code == 200, f"status={r.status_code}")
    j = r.json()
    tr = j.get("retrieval_trace", {})
    traces[mode] = tr
    check(f"  {mode} trace has dense/bm25/rrf/reranker",
          all(k in tr for k in ("dense", "bm25", "rrf", "reranker")), str(list(tr.keys())))
    check(f"  {mode} answer present", isinstance(j.get("answer"), str))

# --- Real reranker path (non-empty corpus expected) ---
tr = traces["hybrid_rerank"]
rrf_n = len(tr.get("rrf", []))
rer_n = len(tr.get("reranker", []))
check("  rrf candidates > 0", rrf_n > 0, f"rrf={rrf_n}")
check("  reranker candidates > 0", rer_n > 0, f"reranker={rer_n}")
check("  final <= top_k_final(3)", rer_n <= 3, f"reranker={rer_n}")
if rer_n:
    first = tr["reranker"][0]
    md = first.get("metadata", {})
    for f in ("original_rrf_rank", "original_rrf_score", "reranker_score", "final_rank"):
        check(f"  reranker[0].metadata.{f} present", f in md, str(md.get(f)))
    check("  reranker[0] chunk_id+source", bool(first.get("chunk_id")) and bool(first.get("source")))

# --- Default behavior: no explicit mode => dense ---
r = client.post("/v1/ask", json={"question": "What was the effective date of the 2024 Employee Handbook?"})
j = r.json()
tr = j["retrieval_trace"]
check("default mode dense => bm25 trace empty", len(tr.get("bm25", [])) == 0)
check("default => rrf trace empty", len(tr.get("rrf", [])) == 0)
check("default => reranker trace empty", len(tr.get("reranker", [])) == 0)
check("default => dense retrieval ran (dense>0 on matching query)", len(tr.get("dense", [])) > 0,
      f"dense={len(tr.get('dense', []))}")

# --- Legacy endpoint still works ---
dv = client.get("/documents")
check("GET /documents legacy", dv.status_code == 200)
sv = client.post("/search", json={"query": "remote work policy", "top_k": 3})
check("POST /search legacy", sv.status_code == 200, f"status={sv.status_code}")

# --- Failure fallback (API level): reranker errors => trace marked failed, RRF retained ---
class BoomRanker:
    def rerank(self, request):
        raise RuntimeError("boom")

fake = CrossEncoderReranker(_ranker=BoomRanker(), top_k=3)
with patch("backend.api_v1.get_reranker", return_value=fake):
    r = client.post("/v1/ask", json={"question": "remote work policy", "retrieval_mode": "hybrid_rerank"})
    j = r.json()
    tr = j["retrieval_trace"]
    check("fallback: /v1/ask still 200", r.status_code == 200)
    check("fallback: RRF candidates retained", len(tr.get("rrf", [])) > 0)
    check("fallback: reranker trace non-empty (kept pool)", len(tr.get("reranker", [])) > 0)
    if tr.get("reranker"):
        check("fallback: reranker status='failed'",
              tr["reranker"][0].get("metadata", {}).get("reranker_status") == "failed",
              str(tr["reranker"][0].get("metadata", {}).get("reranker_status")))

print("\n=== RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
