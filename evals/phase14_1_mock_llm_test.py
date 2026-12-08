"""Phase 14.1 — Mock LLM test: proves the grounding pipeline works with a valid answer."""
from backend.verifier import CitationVerifier
from backend.confidence import ConfidenceEstimator
from backend.interfaces import RetrievalResult

# 1. Simulate the retrieval context (what the LLM WOULD receive)
context = [
    RetrievalResult(
        chunk_id="eaf19b71022943d58c8d5a6263206de7:4",
        score=1.0,
        rank=1,
        source="Syllabus_System_Discipline.pdf",
        content=(
            "Section 9: Databases\n"
            "ER model. Relational model: relational algebra, tuple calculus, SQL. "
            "Integrity constraints, normal forms. File organization, indexing "
            "(e.g., B and B+ trees). Transactions and concurrency control"
        ),
        metadata={
            "document_id": "eaf19b71022943d58c8d5a6263206de7",
            "chunk": 4,
            "page": 1,
            "source": "Syllabus_System_Discipline.pdf",
        },
    ),
]

# 2. Mock LLM answer
mock_answer = (
    "Section 9 covers the ER model, relational model, relational algebra, "
    "tuple calculus, SQL, integrity constraints, normal forms, file organization, "
    "indexing, transactions, and concurrency control."
)

print("=== MOCK LLM ANSWER ===")
print(mock_answer)
print()

# 3. Run verifier
verifier = CitationVerifier()
verification = verifier.verify(mock_answer, context)
print("=== VERIFICATION ===")
print("Claims:", len(verification["claims"]))
for c in verification["claims"]:
    print(f"  [{c['verdict']}] score={c['support_score']} | {c['claim'][:80]}")
print("Citations:", len(verification["citations"]))
for cite in verification["citations"]:
    print(f"  [{cite['verdict']}] source={cite['source']} page={cite['page']}")
print("Metrics:", verification["metrics"])
print()

# 4. Run confidence estimator
estimator = ConfidenceEstimator()
conf = estimator.estimate(
    dense_results=context,
    bm25_results=[],
    rrf_results=[],
    reranker_results=[],
    grounding_ratio=verification["metrics"]["grounding_ratio"],
    retrieval_mode="dense",
)
print("=== CONFIDENCE ===")
print(f"  retrieval_confidence: {conf.retrieval_confidence}")
print(f"  grounding_confidence: {conf.grounding_confidence}")
print(f"  overall_score: {conf.overall_score}")
print(f"  level: {conf.level}")
print(f"  abstention_flag: {conf.abstention_flag}")

if conf.abstention_flag:
    print("\nRESULT: ABSTAINED (unexpected with valid answer)")
else:
    print(f"\nRESULT: ANSWERED with grounding={conf.grounding_confidence} (expected)")
