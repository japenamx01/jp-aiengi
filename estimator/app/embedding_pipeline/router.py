"""HTTP layer: ``POST /embeddings/ingest`` (persist) and ``POST /search`` (Session 8).

NOTA: routers "delgados": validan (Pydantic), piden dependencias y traducen
excepciones a códigos HTTP. La lógica vive en ingest.py (transacción) y
store.py (SQL), que no saben nada de HTTP.

Por qué ``async def`` ahora (en la Sesión 07 era ``def``): la BD se usa con
asyncpg, que es async. La única llamada bloqueante (el SDK de OpenAI) se manda
a un hilo con ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db_session
from app.dependencies import get_chunker, get_embedder
from app.embedding_pipeline import store
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.ingest import (
    DuplicateDocumentError,
    EmbeddingFailedError,
    ingest_budget,
)
from app.embedding_pipeline.schemas import (
    DuplicateDocumentResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

log = structlog.get_logger()

# NOTA: el enunciado fija las rutas: /embeddings/ingest (prefijo /embeddings) y
# /search (sin prefijo, y como /embeddings, sin /api/v1). Dos routers.
router = APIRouter(prefix="/embeddings", tags=["embeddings"])
search_router = APIRouter(tags=["search"])


def _require_embedder(embedder: OpenAIEmbedder | None, event: str) -> OpenAIEmbedder:
    if embedder is None:
        # NOTA: mensaje genérico al cliente y el motivo real en el log.
        log.error(event, reason="embedder_unavailable_no_openai_key")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")
    return embedder


@router.post(
    "/ingest",
    response_model=IngestResponse,
    # NOTA: declarar el 409 hace que Swagger documente también ese cuerpo.
    responses={409: {"model": DuplicateDocumentResponse}},
)
async def ingest(
    request: IngestRequest,
    session: AsyncSession = Depends(get_db_session),
    chunker: JSONStructuralChunker = Depends(get_chunker),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
) -> IngestResponse | JSONResponse:
    """Chunk + embed one budget and persist it as a document with its chunks,
    in a single transaction. 409 if ``source_path`` was already ingested."""
    embedder = _require_embedder(embedder, "embeddings_ingest_failed")

    try:
        return await ingest_budget(
            session,
            source_path=request.source_path,
            document_type=request.document_type,
            budget=request.content,
            chunker=chunker,
            embedder=embedder,
        )
    except DuplicateDocumentError as exc:
        log.info(
            "embeddings_ingest_duplicate",
            source_path=request.source_path,
            document_id=exc.document_id,
        )
        # NOTA: JSONResponse y no HTTPException: el enunciado quiere
        # ``document_id`` al mismo nivel que ``detail``, y HTTPException solo
        # permite el campo ``detail``. Con el id, el cliente sabe qué documento ya existe.
        return JSONResponse(
            status_code=409,
            content=DuplicateDocumentResponse(document_id=exc.document_id).model_dump(),
        )
    except EmbeddingFailedError as exc:
        log.error("embeddings_ingest_failed", reason="embedding_api_error", error=str(exc)[:300])
        raise HTTPException(status_code=500, detail="Failed to generate embeddings.") from exc
    except Exception as exc:  # noqa: BLE001 — BD caída, error de SQL...
        log.error(
            "embeddings_ingest_failed",
            reason="persistence_error",
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(status_code=500, detail="Failed to persist the document.") from exc


@search_router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_db_session),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
) -> SearchResponse:
    """Embed the query with the SAME model used at ingest and return the k
    nearest chunks by cosine distance. An empty corpus is a 200 with no results."""
    embedder = _require_embedder(embedder, "search_failed")
    started = time.perf_counter()

    try:
        # NOTA: mismo modelo que en la ingesta (text-embedding-3-small). Vectores
        # de modelos distintos viven en espacios distintos: compararlos no tiene
        # sentido aunque tengan la misma dimensión.
        query_vector = await asyncio.to_thread(embedder.embed_one, request.query)
    except Exception as exc:  # noqa: BLE001
        log.error("search_failed", reason="embedding_api_error", error=str(exc)[:300])
        raise HTTPException(status_code=500, detail="Failed to embed the query.") from exc
    embedded_at = time.perf_counter()

    try:
        rows = await store.search_chunks(session, query_vector, request.k)
    except Exception as exc:  # noqa: BLE001
        log.error(
            "search_failed",
            reason="database_error",
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(status_code=500, detail="Failed to run the search.") from exc
    finished = time.perf_counter()

    response = SearchResponse(
        query=request.query,
        k=request.k,
        search_time_ms=round((finished - started) * 1000),
        embedding_time_ms=round((embedded_at - started) * 1000),
        db_time_ms=round((finished - embedded_at) * 1000),
        results=[
            SearchResult(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_type=row.chunk_type,
                content=row.content,
                distance=row.distance,
                metadata=row.metadata_,
            )
            for row in rows
        ],
    )
    log.info(
        "search_done",
        k=request.k,
        results=len(response.results),
        top_distance=response.results[0].distance if response.results else None,
        search_time_ms=response.search_time_ms,
        embedding_time_ms=response.embedding_time_ms,
        db_time_ms=response.db_time_ms,
    )
    return response
