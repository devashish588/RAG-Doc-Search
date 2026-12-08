"""API v1 router with structured contracts."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.ingestion import (
    safe_upload_name,
    delete_document,
    delete_idle_document,
    find_active_duplicate,
    get_document_status,
    list_document_statuses,
    register_document,
)
from backend.ingestion_queue import start as start_ingestion_worker, stop as stop_ingestion_worker, submit as submit_job
from backend.llm import llm_available
from backend.models import Chunk, Document, IngestionJob, canonical_chunk_id, canonical_job_id
from backend.retrieval import run_search, run_search_dense, run_search_bm25, run_search_hybrid
from backend.reranker import get_reranker
from backend.schemas import SearchRequest as LegacySearchRequest
from backend.schemas import (
    Confidence,
    ConfidenceSignals,
    Citation as SchemaCitation,
    GroundingMetrics,
)
from backend.verifier import get_verifier
from backend.confidence import get_confidence_estimator
from backend.vector_store import get_embeddings
from backend.settings import (
    MAX_UPLOAD_MB,
    SUPPORTED_EXTENSIONS,
    UPLOAD_DIR,
    ensure_runtime_dirs,
)
from backend.api_errors import (
    APIError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    InvalidFileTypeError,
    QueueFullError,
)
from backend.interfaces import RetrievalResult, RetrievalTrace


router = APIRouter(prefix="/v1")


def _pdf_evidence(document_id: str, page: int):
    """Resolve evidence only through a registered document, never user paths."""
    import json
    from backend.settings import DATA_DIR
    document = get_document_status(document_id)
    if not document:
        raise DocumentNotFoundError(document_id)
    summary = document.get('extraction_summary') or {}
    manifest = Path(summary.get('manifest_path', ''))
    root = (DATA_DIR/'pdf_assets'/'v2').resolve()
    if summary.get('extraction_version') != 2 or not manifest.resolve().is_relative_to(root) or not manifest.is_file():
        raise APIError(code='EVIDENCE_UNAVAILABLE',message='Reindex this PDF to generate version 2 evidence.',status_code=404)
    if page < 1 or page > summary.get('page_count',0):
        raise APIError(code='PAGE_NOT_FOUND',message='PDF page does not exist.',status_code=404)
    return json.loads((manifest.parent/f'page-{page}.json').read_text(encoding='utf-8')),manifest.parent


@router.get('/documents/{document_id}/evidence/{page}')
def get_pdf_page_evidence(document_id: str, page: int):
    evidence,_ = _pdf_evidence(document_id,page)
    evidence['asset_base_url'] = f'/v1/documents/{document_id}/evidence/{page}/assets/'
    return evidence


@router.get('/documents/{document_id}/evidence/{page}/assets/{asset_name}')
def get_pdf_evidence_asset(document_id: str, page: int, asset_name: str):
    evidence,directory = _pdf_evidence(document_id,page)
    allowed = {Path(evidence['page_asset']).name}
    allowed.update(Path(r['asset']).name for r in evidence['regions'])
    allowed.update(Path(r['context_asset']).name for r in evidence['regions'] if r.get('context_asset'))
    allowed.update(Path(t['asset']).name for t in evidence['tables'])
    if asset_name not in allowed or not (directory/asset_name).is_file():
        raise APIError(code='ASSET_NOT_FOUND',message='PDF evidence asset does not exist.',status_code=404)
    return FileResponse(directory/asset_name,media_type='image/png')


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------

class IngestResponse(BaseModel):
    job_id: str
    document_id: str
    status: str = "queued"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    source: str | None = Field(default=None, description="Optional filename filter")
    top_k_dense: int = Field(default=10, ge=1, le=50)
    top_k_sparse: int = Field(default=10, ge=1, le=50)
    top_k_fused: int = Field(default=20, ge=1, le=50)
    top_k_final: int = Field(default=5, ge=1, le=20)
    retrieval_mode: str = Field(default="dense", pattern="^(dense|sparse|hybrid|hybrid_rerank)$")


class RetrievedChunk(BaseModel):
    """A single retrieved chunk exposed to the frontend."""
    chunk_id: str
    source: str
    text: str
    score: float
    rank: int
    page: int | None = None
    metadata: dict[str, Any] = {}


class AskResponse(BaseModel):
    answer: str
    answer_mode: str = "unknown"
    inference: dict[str, Any] | None = None
    status: str  # "answered" | "insufficient_context" | "failed"
    citations: list[SchemaCitation] = []
    retrieved_chunks: list[RetrievedChunk] = []
    confidence: Confidence | None = None
    grounding_metrics: GroundingMetrics | None = None
    retrieval_trace: RetrievalTrace


class DocumentListResponse(BaseModel):
    documents: list[dict[str, Any]]


class DocumentDetailResponse(BaseModel):
    document: dict[str, Any]


class DeleteResponse(BaseModel):
    document_id: str
    filename: str
    deleted_chunks: int
    message: str


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

async def _save_upload(upload: UploadFile, dest: Path) -> str:
    from backend.uploads import save_upload
    return await save_upload(upload, dest, MAX_UPLOAD_MB)


def _extract_retrieved_chunks(
    dense_results: list,
    bm25_results: list,
    rrf_results: list,
    reranker_results: list,
    retrieval_mode: str,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Extract the final-stage retrieval chunks for the frontend.

    Uses the most refined stage available for the given mode:
    - hybrid_rerank: reranker results (most refined)
    - hybrid: rrf results
    - sparse: bm25 results
    - dense: dense results
    """
    if retrieval_mode == "hybrid_rerank" and reranker_results:
        raw = reranker_results
    elif retrieval_mode in ("hybrid", "hybrid_rerank") and rrf_results:
        raw = rrf_results
    elif retrieval_mode == "sparse" and bm25_results:
        raw = bm25_results
    elif dense_results:
        raw = dense_results
    else:
        raw = []

    # Show the same chunks that were used as answer context (top-k for mode).
    if limit is not None:
        raw = raw[:limit]

    chunks = []
    for r in raw:
        meta = r.metadata if hasattr(r, "metadata") else {}
        page = meta.get("page")
        if isinstance(page, str) and page.isdigit():
            page = int(page)
        elif not isinstance(page, int):
            page = None
        chunks.append(RetrievedChunk(
            chunk_id=r.chunk_id,
            source=r.source,
            text=r.content,
            score=r.score,
            rank=r.rank,
            page=page,
            metadata=meta,
        ))
    return chunks


def _decode_highlight_boxes(metadata: dict[str, Any]) -> list | None:
    """Decode a chunk's highlight_boxes metadata (stored as a JSON string)."""
    import json
    raw = metadata.get('highlight_boxes')
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _build_citations_from_verification(verification_result: dict[str, Any]) -> list[SchemaCitation]:
    """Build citations from verification output."""
    citations = []
    for cite in verification_result.get("citations", []):
        citations.append(SchemaCitation(
            claim=cite.get("claim", ""),
            source=cite.get("source"),
            page=cite.get("page"),
            chunk_id=cite.get("chunk_id"),
            verdict=cite.get("verdict", "unsupported"),
            text_snippet=cite.get("claim", "")[:200],
            highlight_boxes=cite.get("highlight_boxes"),
        ))
    return citations


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_document_v1(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename:
        raise APIError(
            code="MISSING_FILENAME",
            message="A filename is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    name = safe_upload_name(file.filename)
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidFileTypeError(name, sorted(SUPPORTED_EXTENSIONS))

    ensure_runtime_dirs()
    doc_id = canonical_job_id("").replace("job:", "")  # will be replaced by uuid
    from uuid import uuid4
    doc_id = uuid4().hex
    dest = UPLOAD_DIR / f"{doc_id}_{name}"
    content_hash = await _save_upload(file, dest)

    duplicate = find_active_duplicate(content_hash)
    if duplicate:
        dest.unlink(missing_ok=True)
        raise DuplicateDocumentError(duplicate["filename"])

    register_document(document_id=doc_id, filename=name, stored_path=dest, content_hash=content_hash)
    if not submit_job(doc_id, dest, name):
        delete_document(doc_id)
        dest.unlink(missing_ok=True)
        raise QueueFullError()

    job_id = canonical_job_id(doc_id)
    return IngestResponse(job_id=job_id, document_id=doc_id, status="queued")


@router.post("/ask", response_model=AskResponse)
async def ask_v1(request: AskRequest) -> AskResponse:
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(_ask_v1_sync,request)


def _ask_v1_sync(request: AskRequest) -> AskResponse:
    # Dense, BM25, and Hybrid retrieval are active in Phase 5
    try:
        source_filter = getattr(request, "source", None)

        if request.retrieval_mode == "dense":
            # Dense only mode
            dense_results = run_search_dense(
                query=request.question,
                k=request.top_k_dense,
                source=source_filter,
            )
            bm25_results = []
            rrf_results = []
            reranker_results = []
            # Answer generation uses the dense results (limited by top_k_dense)
            legacy_req = LegacySearchRequest(
                query=request.question,
                top_k=request.top_k_dense,
                source=source_filter,
            )
            search_res = run_search(legacy_req, retrieval_results=dense_results)
        elif request.retrieval_mode == "sparse":
            # BM25 only mode
            dense_results = []
            bm25_results = run_search_bm25(
                query=request.question,
                k=request.top_k_sparse,
                source=source_filter,
            )
            rrf_results = []
            reranker_results = []
            # Answer generation uses the BM25 results (limited by top_k_sparse)
            legacy_req = LegacySearchRequest(
                query=request.question,
                top_k=request.top_k_sparse,
                source=source_filter,
            )
            search_res = run_search(legacy_req, retrieval_results=bm25_results)
        elif request.retrieval_mode == "hybrid_rerank":
            # Hybrid RRF + Cross-Encoder reranking
            dense_results = run_search_dense(
                query=request.question,
                k=request.top_k_dense,
                source=source_filter,
            )
            bm25_results = run_search_bm25(
                query=request.question,
                k=request.top_k_sparse,
                source=source_filter,
            )
            rrf_results = run_search_hybrid(
                query=request.question,
                k=request.top_k_fused,
                top_k_dense=request.top_k_dense,
                top_k_sparse=request.top_k_sparse,
                top_k_fused=request.top_k_fused,
                source=source_filter,
            )
            # Rerank the RRF candidate pool (top_k_fused) down to top_k_final.
            reranker = get_reranker()
            reranker_results = reranker.rerank(
                query=request.question,
                candidates=rrf_results,
                top_k=request.top_k_final,
            )
            # Answer generation uses the reranked context (limited by top_k_final)
            legacy_req = LegacySearchRequest(
                query=request.question,
                top_k=request.top_k_final,
                source=source_filter,
            )
            search_res = run_search(legacy_req, retrieval_results=reranker_results)
        else:  # hybrid mode
            # Hybrid RRF mode
            dense_results = run_search_dense(
                query=request.question,
                k=request.top_k_dense,
                source=source_filter,
            )
            bm25_results = run_search_bm25(
                query=request.question,
                k=request.top_k_sparse,
                source=source_filter,
            )
            rrf_results = run_search_hybrid(
                query=request.question,
                k=request.top_k_fused,
                top_k_dense=request.top_k_dense,
                top_k_sparse=request.top_k_sparse,
                top_k_fused=request.top_k_fused,
                source=source_filter,
            )
            reranker_results = []
            # Answer generation uses the RRF results (limited by top_k_fused)
            legacy_req = LegacySearchRequest(
                query=request.question,
                top_k=request.top_k_fused,
                source=source_filter,
            )
            search_res = run_search(legacy_req, retrieval_results=rrf_results)
    except ValueError as exc:
        raise APIError(
            code="INVALID_QUERY",
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc
    except Exception as exc:
        raise APIError(
            code="SEARCH_FAILED",
            message=f"Search failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        ) from exc

    # Build evaluation context from search results (the evidence the LLM saw)
    eval_context = []
    for i, r in enumerate(search_res.results):
        chunk_id_str = str(r.metadata.get("document_id", "")) + ":" + str(r.metadata.get("chunk", i))
        eval_context.append(RetrievalResult(
            chunk_id=chunk_id_str,
            score=r.score,
            rank=i + 1,
            source=r.source,
            content=r.text,
            metadata=r.metadata,
        ))

    # Text similarity cannot adjudicate pixels or derived calculations. Local
    # answers expose source references and unverified status, not fake scores.
    if search_res.inference is not None:
        local=search_res.inference
        visible=[RetrievedChunk(chunk_id=r.chunk_id,source=r.source,text=r.content,score=r.score,
                    rank=r.rank,page=r.metadata.get('page'),metadata=r.metadata) for r in eval_context]
        citations=[]
        if search_res.inference_status=='answered':
            claims=(local.get('grounding') or {}).get('claims',[])
            if local.get('grounding_status') in ('model_checked','source_rule_checked') and claims:
                for claim in claims:
                    for proof in claim['evidence']:
                        r=eval_context[proof['context_index']-1]
                        citations.append(SchemaCitation(claim=claim['text'],source=r.source,
                            page=r.metadata.get('page'),chunk_id=r.chunk_id,
                            verdict='rule_supported' if local.get('grounding_status')=='source_rule_checked' else 'model_supported',
                            text_snippet=proof.get('quote') or 'Image evidence: '+proof.get('url',''),
                            highlight_boxes=_decode_highlight_boxes(r.metadata)))
            else:
                for index in local.get('citations',[]):
                    r=eval_context[index-1]
                    citations.append(SchemaCitation(claim=search_res.answer,source=r.source,
                        page=r.metadata.get('page'),chunk_id=r.chunk_id,verdict='unverified',
                        text_snippet=r.content[:200],
                        highlight_boxes=_decode_highlight_boxes(r.metadata)))
        from backend.answer_composer import compose
        composed, composed_status, local, mode = compose(request.question,search_res.answer,
            search_res.inference_status or 'failed',local)
        if mode == 'general_knowledge':citations=[]
        return AskResponse(answer=composed,answer_mode=mode or search_res.answer_mode,
            status=composed_status,inference=local,citations=citations,
            retrieved_chunks=visible,confidence=None,grounding_metrics=None,
            retrieval_trace=RetrievalTrace(dense=dense_results,bm25=bm25_results,rrf=rrf_results,reranker=reranker_results))

    # Verify claims against evidence
    verifier = get_verifier()
    confidence_estimator = get_confidence_estimator()
    verification_output = verifier.verify(search_res.answer, eval_context)
    raw_citations = verification_output.get("citations", [])
    g_metrics = verification_output.get("metrics", {})

    # Estimate confidence from retrieval signals + grounding
    trace_dict = {
        "dense": dense_results,
        "bm25": bm25_results,
        "rrf": rrf_results,
        "reranker": reranker_results,
    }

    conf_output = confidence_estimator.estimate(
        dense_results=dense_results,
        bm25_results=bm25_results,
        rrf_results=rrf_results,
        reranker_results=reranker_results,
        grounding_ratio=g_metrics.get("grounding_ratio", 0.0),
        retrieval_mode=request.retrieval_mode,
        answer_mode=search_res.answer_mode,
    )

    schema_citations = _build_citations_from_verification(verification_output)

    # Extract the final-stage retrieval chunks for the frontend
    retrieved_chunks = _extract_retrieved_chunks(
        dense_results=dense_results,
        bm25_results=bm25_results,
        rrf_results=rrf_results,
        reranker_results=reranker_results,
        retrieval_mode=request.retrieval_mode,
        limit={
            "dense": request.top_k_dense,
            "sparse": request.top_k_sparse,
            "hybrid": request.top_k_fused,
            "hybrid_rerank": request.top_k_final,
        }.get(request.retrieval_mode),
    )

    conf_obj = Confidence(
        overall_score=conf_output.overall_score,
        level=conf_output.level,
        retrieval_confidence=conf_output.retrieval_confidence,
        grounding_confidence=conf_output.grounding_confidence,
        abstention_flag=conf_output.abstention_flag,
        signals=ConfidenceSignals(
            dense=conf_output.signals.dense,
            bm25=conf_output.signals.bm25,
            rrf=conf_output.signals.rrf,
            reranker=conf_output.signals.reranker,
            grounding=conf_output.signals.grounding,
        ),
    )

    grounding_metrics_obj = GroundingMetrics(
        total_claims=g_metrics.get("total_claims", 0),
        supported_claims=g_metrics.get("supported_claims", 0),
        unsupported_claims=g_metrics.get("unsupported_claims", 0),
        grounding_ratio=g_metrics.get("grounding_ratio", 0.0),
        citation_coverage=g_metrics.get("citation_coverage", 0.0),
        citation_accuracy=g_metrics.get("citation_accuracy", 0.0),
    )

    # Determine response status & abstention guardrail
    if not search_res.results or conf_output.abstention_flag:
        response_status = "insufficient_context"
        final_answer = "I don't have enough evidence in the provided documents to answer this reliably."
        final_citations = []
    else:
        response_status = "answered"
        final_answer = search_res.answer
        final_citations = schema_citations

    # Observability: log response contract summary
    import logging
    _log = logging.getLogger("rag.structured")
    _log.info(
        "retrieval_response_summary: mode=%s retrieval_count=%d response_chunk_count=%d "
        "citation_count=%d grounding_context_count=%d status=%s",
        request.retrieval_mode,
        len(dense_results) + len(bm25_results) + len(rrf_results) + len(reranker_results),
        len(retrieved_chunks),
        len(final_citations),
        len(eval_context),
        response_status,
    )

    return AskResponse(
        answer=final_answer,
        answer_mode=search_res.answer_mode if response_status == "answered" else "abstained",
        status=response_status,
        citations=final_citations,
        retrieved_chunks=retrieved_chunks,
        confidence=conf_obj,
        grounding_metrics=grounding_metrics_obj,
        retrieval_trace=RetrievalTrace(
            dense=dense_results,
            bm25=bm25_results,
            rrf=rrf_results,
            reranker=reranker_results,
        ),
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents_v1() -> DocumentListResponse:
    return DocumentListResponse(documents=list_document_statuses())


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
async def get_document_v1(document_id: str) -> DocumentDetailResponse:
    record = get_document_status(document_id)
    if not record:
        raise DocumentNotFoundError(document_id)
    return DocumentDetailResponse(document=record)


@router.delete("/documents/{document_id}", response_model=DeleteResponse)
async def delete_document_v1(document_id: str) -> DeleteResponse:
    result = delete_idle_document(document_id)
    if not result:
        raise DocumentNotFoundError(document_id)
    return DeleteResponse(**result)
