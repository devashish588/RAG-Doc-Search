from datetime import datetime, timezone
import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from threading import RLock
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.settings import CHUNK_OVERLAP, CHUNK_SIZE, SUPPORTED_EXTENSIONS, DATA_DIR
from backend.vector_store import add_documents, delete_by_document

log = logging.getLogger(__name__)

_DOCS: dict[str, dict[str, Any]] = {}
_LOCK = RLock()
_REGISTRY_PATH = DATA_DIR / "document_registry.json"


def _save_registry() -> None:
    """Called under _LOCK; replace atomically so a crash cannot truncate it."""
    _REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = _REGISTRY_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(_DOCS, default=str, ensure_ascii=False), encoding="utf-8")
    temporary.replace(_REGISTRY_PATH)


def restore_document_registry() -> None:
    """Restore durable status and explicitly fail jobs interrupted by shutdown."""
    with _LOCK:
        if not _REGISTRY_PATH.exists():
            return
        records = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
        for document_id, record in records.items():
            record["uploaded_at"] = datetime.fromisoformat(record["uploaded_at"].replace("Z", "+00:00"))
            if record["status"] in {"queued", "processing", "indexing"}:
                record.update(status="failed", error="Ingestion interrupted by server restart. Re-upload the document.",
                              message="Ingestion interrupted; re-upload required.")
            _DOCS[document_id] = record
        _save_registry()


# ---------------------------------------------------------------------------
# Internal state helpers
# ---------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _public(record: dict[str, Any]) -> dict[str, Any]:
    res = {k: record[k] for k in (
        "document_id", "filename", "status",
        "chunks_indexed", "message", "error", "uploaded_at",
    )}
    res["total_chunks"] = record.get("total_chunks")
    res["progress_pct"] = record.get("progress_pct")
    res["extraction_summary"] = record.get("extraction_summary")
    return res


def _update(document_id: str, **fields: Any) -> None:
    with _LOCK:
        if document_id in _DOCS:
            _DOCS[document_id].update(fields)
            _save_registry()


# ---------------------------------------------------------------------------
# Public registry API
# ---------------------------------------------------------------------------

def register_document(document_id: str, filename: str, stored_path: Path, content_hash: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "document_id":   document_id,
        "filename":      filename,
        "stored_path":   str(stored_path),
        "content_hash":  content_hash,
        "status":        "queued",
        "chunks_indexed": 0,
        "total_chunks":   None,
        "progress_pct":   None,
        "message":       "Document queued for ingestion.",
        "error":         None,
        "uploaded_at":   _now(),
    }
    with _LOCK:
        _DOCS[document_id] = record
        _save_registry()
    return _public(record)


def find_active_duplicate(content_hash: str | None) -> dict[str, Any] | None:
    """Reject identical content while queued, indexing or already searchable.

    Failed records remain retryable; deleting a completed record also permits
    an intentional re-upload. Filenames are not content identity.
    """
    if not content_hash:
        return None
    with _LOCK:
        for record in _DOCS.values():
            if record.get("content_hash") == content_hash and record.get("status") in {"queued", "processing", "indexing", "complete", "indexed"}:
                return _public(record)
    return None


def get_document_status(document_id: str) -> dict[str, Any] | None:
    with _LOCK:
        record = _DOCS.get(document_id)
        return _public(record) if record else None


def list_document_statuses() -> list[dict[str, Any]]:
    with _LOCK:
        return [_public(r) for r in _DOCS.values()]


def _remove_from_bm25(document_id: str) -> None:
    """Keep the sparse index in sync with Chroma on delete.

    Without this, deleted documents keep being returned by sparse / hybrid
    retrieval (and cited in answers) until the BM25 index is rebuilt.
    """
    try:
        from backend.bm25_index import BM25_WRITE_LOCK, get_bm25_index
        with BM25_WRITE_LOCK:
            index = get_bm25_index()
            if index.remove_document(document_id):
                index.save()
    except Exception:
        log.exception("Failed to remove %s from BM25 index", document_id)


def delete_document(document_id: str) -> dict[str, Any] | None:
    with _LOCK:
        record = _DOCS.get(document_id)
        if not record:
            return None
        filename = record["filename"]
        stored_path = Path(record["stored_path"])
        _DOCS.pop(document_id, None)
        _save_registry()

    deleted_chunks = delete_by_document(document_id)
    _remove_from_bm25(document_id)
    from backend.visual_ingestion import remove_hints
    remove_hints(document_id)
    if stored_path.exists():
        stored_path.unlink(missing_ok=True)

    return {
        "document_id": document_id,
        "filename": filename,
        "deleted_chunks": deleted_chunks,
        "message": "Document deleted.",
    }


def delete_idle_document(document_id: str) -> dict[str, Any] | None:
    """User deletion cannot race a queued worker and leave orphaned indexes.

    Queue-rejection cleanup still uses delete_document before a job is accepted.
    Hold the registry lock through the status check and record removal.
    """
    from backend.api_errors import APIError
    with _LOCK:
        record = _DOCS.get(document_id)
        if record and record['status'] in {'queued', 'processing', 'indexing'}:
            raise APIError(code='DOCUMENT_BUSY', status_code=409,
                message='Wait for indexing to finish before deleting this document.')
        return delete_document(document_id)


# ---------------------------------------------------------------------------
# Document processing
# ---------------------------------------------------------------------------

def _load(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    if suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")


def _safe_value(v: Any) -> str | int | float | bool:
    return v if isinstance(v, (str, int, float, bool)) else ("" if v is None else str(v))


def _chunk(documents: list[Document], document_id: str, filename: str) -> tuple[list[Document], list[str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks, ids = [], []
    for i, raw in enumerate(splitter.split_documents(documents)):
        text = "\n".join(ln.strip() for ln in raw.page_content.splitlines() if ln.strip())
        if not text:
            continue
        meta = {k: _safe_value(v) for k, v in raw.metadata.items()}
        meta.update(document_id=document_id, source=filename, chunk=i)
        if isinstance(meta.get("page"), int):
            meta["page"] += 1          # LangChain uses 0-based page numbers
        chunks.append(Document(page_content=text, metadata=meta))
        ids.append(f"{document_id}:{i}")
    return chunks, ids


def ingest_document(document_id: str, stored_path: Path, filename: str) -> None:
    """Load, chunk, embed, and index one uploaded document (runs in background)."""
    log.info("Ingesting %s (%s)", filename, document_id)
    try:
        _update(document_id, status="processing", message="Extracting text and building embeddings.", error=None)
        docs = _load(stored_path)
        chunks, ids = _chunk(docs, document_id, filename)
        if not chunks:
            raise ValueError("No extractable text found in the uploaded document.")
        count = add_documents(chunks, ids)
        _update(document_id, status="complete", chunks_indexed=count, message=f"Indexed {count} chunks.", error=None)
    except Exception as exc:
        log.exception("Ingestion failed for %s", document_id)
        _update(document_id, status="failed", message="Ingestion failed.", error=str(exc))


_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')


def safe_upload_name(raw: str) -> str:
    """Reduce a client-supplied filename to a safe display/storage basename.

    Strips any directory part (both forward and backward slashes, so Windows
    paths and "../../a.pdf" become "a.pdf") and replaces characters invalid on
    Windows or awkward in HTML, keeping the extension intact.
    """
    name = unicodedata.normalize("NFKC", raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _UNSAFE_FILENAME_CHARS.sub("_", name).strip()
    stem, ext = os.path.splitext(name)
    if not ext and stem.startswith("."):  # ".txt" is an extension, not a stem
        stem, ext = "", stem
    stem = stem.strip(" .")[:150] or "document"
    return stem + ext.lower()
