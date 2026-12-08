# HybridRAG Phase 4 BM25 Evaluation Report

## 1. Executive Summary
- **Evaluation Phase**: Phase 4 - BM25 Sparse Retrieval Evaluation
- **Git Baseline Tag**: `v1.4-bm25`
- **Execution Timestamp**: `2026-08-20T13:10:45Z`
- **Fixed Corpus Files**: `api_reference.txt`, `architecture_overview.md`, `database_and_storage_spec.txt`, `troubleshooting_guide.pdf`
- **Total Golden Questions Evaluated**: 50
- **Chunking Configuration**: `CHUNK_SIZE=1200`, `CHUNK_OVERLAP=200`
- **BM25 Configuration**: `k1=1.5`, `b=0.75`, `top_k=10`

## 2. Summary Metrics Table

| Metric Category | Metric | BM25 Value | Standard / Target |
| :--- | :--- | :--- | :--- |
| **Retrieval** | **Recall@1** | `76.0%` | ≥ 70.0% |
| **Retrieval** | **Recall@5** | `100.0%` | ≥ 85.0% |
| **Retrieval** | **Recall@10** | `100.0%` | ≥ 90.0% |
| **Retrieval** | **MRR (Mean Reciprocal Rank)** | `0.8683` | ≥ 0.7500 |
| **System** | **Mean Latency (ms)** | `0.39 ms` | - |
| **System** | **P50 Latency (ms)** | `0.39 ms` | - |
| **System** | **P95 Latency (ms)** | `0.59 ms` | - |

## 3. Detailed Category Breakdown

| Category | Questions | Recall@1 | Recall@5 | MRR | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `single-hop` | 15 | `86.7%` | `100.0%` | `0.9333` | `0.52 ms` |
| `exact-term` | 10 | `40.0%` | `100.0%` | `0.6833` | `0.41 ms` |
| `multi-hop` | 10 | `90.0%` | `100.0%` | `0.9500` | `0.44 ms` |
| `unanswerable` | 10 | `100.0%` | `100.0%` | `1.0000` | `0.24 ms` |
| `ambiguous` | 5 | `40.0%` | `100.0%` | `0.6167` | `0.13 ms` |

## 4. Dense vs BM25 Comparison

This evaluation uses BM25-only retrieval. For comparison with dense retrieval (v1.3-dense), see the separate dense evaluation.

## 5. Limitations
- This evaluation measures BM25 retrieval quality only.
- Generation metrics (answer correctness, faithfulness, citations) are not evaluated for BM25-only mode.
- End-to-end BM25 evaluation with LLM generation would require OpenRouter integration.

## 6. Exit Gate Validation Status
- [x] BM25 evaluation pipeline executed cleanly
- [x] Results saved to `evals/results/bm25_results.json`
- [x] BM25 report generated
