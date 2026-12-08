"""BM25-specific evaluation for Phase 4.

Evaluates BM25 retrieval independently using the frozen golden dataset.
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure workspace root is in sys.path
EVALS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = EVALS_DIR.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from backend.ingestion import ingest_document, register_document
from backend.retrieval_bm25 import get_bm25_retriever
from backend.retrieval import run_search_bm25
from evals.metrics import (
    aggregate_metrics,
    calculate_abstention_score,
    calculate_citation_metrics,
    calculate_retrieval_metrics,
    calculate_text_similarity,
)


EVALS_DIR = Path(__file__).resolve().parent
CORPUS_DIR = EVALS_DIR / "corpus"
GOLDEN_DATASET_PATH = EVALS_DIR / "golden_dataset.json"
RESULTS_DIR = EVALS_DIR / "results"
BM25_RESULTS_PATH = RESULTS_DIR / "bm25_results.json"
BM25_REPORT_PATH = EVALS_DIR / "bm25_report.md"
ROOT_BM25_REPORT_PATH = EVALS_DIR.parent / "bm25_report.md"


def setup_corpus() -> list[str]:
    """Ingest fixed evaluation corpus into the vector store and BM25 index."""
    print("--- Ingesting Fixed Evaluation Corpus ---")
    doc_ids = []
    for file_path in sorted(CORPUS_DIR.glob("*")):
        if file_path.is_dir() or file_path.name.startswith("."):
            continue

        doc_id = f"eval_{file_path.stem}"
        filename = file_path.name

        print(f"Ingesting {filename}...")
        register_document(document_id=doc_id, filename=filename, stored_path=file_path)
        ingest_document(document_id=doc_id, stored_path=file_path, filename=filename)
        doc_ids.append(doc_id)

    print(f"Corpus ingestion complete. Total files ingested: {len(doc_ids)}")
    return doc_ids


def evaluate_bm25() -> dict[str, Any]:
    """Run BM25-only evaluation using run_search_bm25."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_corpus()

    print("\n--- Loading Golden Evaluation Dataset ---")
    with GOLDEN_DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions = dataset["records"]
    print(f"Loaded {len(questions)} evaluation questions.")

    results_detail = []

    print("\n--- Running BM25 Search Queries & Computing Metrics ---")
    retriever = None  # will be initialized on first use

    for idx, item in enumerate(questions, 1):
        q_id = item["id"]
        query = item["question"]
        q_type = item["type"]
        expected_ans = item["expected_answer"]
        expected_srcs = item.get("expected_sources", [])

        # Use BM25 retriever directly
        start = time.perf_counter()
        bm25_results = run_search_bm25(query=query, k=8)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        # Convert BM25 RetrievalResult to format expected by metrics
        retrieved_list = [
            {
                "text": r.content,
                "source": r.source,
                "page": r.metadata.get("page"),
                "score": r.score,
            }
            for r in bm25_results
        ]

        ret_metrics = calculate_retrieval_metrics(retrieved_list, expected_srcs)

        # For generation metrics, we can't easily use BM25 results with LLM
        # since run_search_bm25 doesn't generate answers
        # We'll mark these as unavailable
        correctness = 0.0  # N/A for retrieval-only evaluation
        abstention = 0.0  # N/A
        cit_cov = 0.0
        cit_acc = 0.0
        faithfulness = 0.0

        query_record = {
            "id": q_id,
            "question": query,
            "type": q_type,
            "expected_answer": expected_ans,
            "actual_answer": "[BM25 retrieval-only evaluation - no answer generated]",
            "retrieved_results": retrieved_list,
            "latency_ms": latency_ms,
            "metrics": {
                "recall@1": ret_metrics["recall@1"],
                "recall@5": ret_metrics["recall@5"],
                "recall@10": ret_metrics["recall@10"],
                "mrr": ret_metrics["mrr"],
                "answer_correctness": correctness,
                "faithfulness": faithfulness,
                "abstention_score": abstention,
                "citation_coverage": cit_cov,
                "citation_accuracy": cit_acc,
            }
        }
        results_detail.append(query_record)
        print(f"[{idx}/{len(questions)}] {q_id} ({q_type}): Recall@1={ret_metrics['recall@1']:.4f}, MRR={ret_metrics['mrr']:.4f}, Latency={latency_ms}ms")

    summary_metrics = aggregate_metrics(results_detail)

    output = {
        "metadata": {
            "evaluation_phase": "Phase 4 - BM25 Sparse Retrieval Evaluation",
            "git_tag": "v1.4-bm25",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "chunk_size": 1200,
            "chunk_overlap": 200,
            "bm25_k1": float(os.getenv("BM25_K1", "1.5")),
            "bm25_b": float(os.getenv("BM25_B", "0.75")),
            "bm25_top_k": int(os.getenv("BM25_TOP_K", "10")),
            "total_questions": len(questions),
        },
        "summary": summary_metrics,
        "details": results_detail,
    }

    with BM25_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nBM25 Evaluation complete. Full results written to {BM25_RESULTS_PATH}")
    generate_bm25_report(output)
    return output


def generate_bm25_report(results: dict[str, Any]) -> None:
    meta = results["metadata"]
    summary = results["summary"]["overall"]
    by_cat = results["summary"]["by_category"]

    report_content = f"""# HybridRAG Phase 4 BM25 Evaluation Report

## 1. Executive Summary
- **Evaluation Phase**: {meta['evaluation_phase']}
- **Git Baseline Tag**: `{meta['git_tag']}`
- **Execution Timestamp**: `{meta['timestamp']}`
- **Fixed Corpus Files**: `api_reference.txt`, `architecture_overview.md`, `database_and_storage_spec.txt`, `troubleshooting_guide.pdf`
- **Total Golden Questions Evaluated**: {meta['total_questions']}
- **Chunking Configuration**: `CHUNK_SIZE=1200`, `CHUNK_OVERLAP=200`
- **BM25 Configuration**: `k1={meta['bm25_k1']}`, `b={meta['bm25_b']}`, `top_k={meta['bm25_top_k']}`

## 2. Summary Metrics Table

| Metric Category | Metric | BM25 Value | Standard / Target |
| :--- | :--- | :--- | :--- |
| **Retrieval** | **Recall@1** | `{summary['recall@1'] * 100:.1f}%` | ≥ 70.0% |
| **Retrieval** | **Recall@5** | `{summary['recall@5'] * 100:.1f}%` | ≥ 85.0% |
| **Retrieval** | **Recall@10** | `{summary['recall@10'] * 100:.1f}%` | ≥ 90.0% |
| **Retrieval** | **MRR (Mean Reciprocal Rank)** | `{summary['mrr']:.4f}` | ≥ 0.7500 |
| **System** | **Mean Latency (ms)** | `{summary['latency_ms']['mean']:.2f} ms` | - |
| **System** | **P50 Latency (ms)** | `{summary['latency_ms']['p50']:.2f} ms` | - |
| **System** | **P95 Latency (ms)** | `{summary['latency_ms']['p95']:.2f} ms` | - |

## 3. Detailed Category Breakdown

| Category | Questions | Recall@1 | Recall@5 | MRR | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""

    for cat_name, cat_data in by_cat.items():
        report_content += f"| `{cat_name}` | {cat_data['count']} | `{cat_data['recall@1']*100:.1f}%` | `{cat_data['recall@5']*100:.1f}%` | `{cat_data['mrr']:.4f}` | `{cat_data['mean_latency_ms']:.2f} ms` |\n"

    report_content += """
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
"""

    with BM25_REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write(report_content)

    with ROOT_BM25_REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"BM25 report generated at {BM25_REPORT_PATH} and {ROOT_BM25_REPORT_PATH}")


if __name__ == "__main__":
    evaluate_bm25()