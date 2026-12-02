"""Persistent ingest: one budget -> one document + its embedded chunks, atomically.

NOTA: el orden sigue el enunciado y TODO ocurre dentro de una única transacción:

    1. ¿existe ya un documento con ese source_path?  -> DuplicateDocumentError (409)
    2. INSERT en documents (flush: obtenemos su id, sin confirmar)
    3. chunker estructural sobre el JSON
    4. embedder por lotes (una llamada embeddings.create con todos los textos)
    5. add_all de las filas de chunks
    6. COMMIT

Si el paso 4 falla (OpenAI caído, rate limit agotado), la excepción sale del
bloque ``session.begin()`` y SQLAlchemy hace ROLLBACK: el documento del paso 2
desaparece y no queda ningún ``documents`` huérfano sin chunks.

Coste de este diseño: la transacción (y su conexión del pool) sigue abierta
mientras esperamos a OpenAI. Con un presupuesto por llamada son
milisegundos-segundos y es aceptable; para ingestas masivas se embebería antes
de abrir la transacción, o de forma asíncrona (por eso ``embedding`` es nullable).
"""

from __future__ import annotations

import asyncio
import time

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.embedding_pipeline import store
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import Budget, IngestResponse

log = structlog.get_logger()


class DuplicateDocumentError(Exception):
    """A document with the same ``source_path`` was already ingested."""

    def __init__(self, document_id: int) -> None:
        super().__init__(f"Document already ingested (id={document_id})")
        self.document_id = document_id


class EmbeddingFailedError(Exception):
    """The embeddings API failed; the transaction was rolled back."""


def document_metadata(budget: Budget) -> dict:
    """Document-level metadata, stored ONCE in ``documents.metadata``.

    NOTA: sin el nombre del cliente (dato sensible, Sesión 6 PII): para buscar
    trabajos parecidos no aporta nada y no queremos replicarlo en otra BD.
    """
    return {
        "budget_id": budget.budget_id,
        "client_sector": budget.client_metadata.sector,
        "client_country": budget.client_metadata.country,
        "project_summary": budget.project_summary,
        "main_technology": budget.main_technology,
        "year": budget.year,
        "total_estimated_hours": budget.total_estimated_hours,
        "components_count": len(budget.components),
    }


async def ingest_budget(
    session: AsyncSession,
    *,
    source_path: str,
    document_type: str,
    budget: Budget,
    chunker: JSONStructuralChunker,
    embedder: OpenAIEmbedder,
) -> IngestResponse:
    """Run the 6 steps above in one transaction and return ids + metrics."""
    started = time.perf_counter()

    # NOTA: ``session.begin()`` abre la transacción; al salir del bloque hace
    # COMMIT si todo fue bien o ROLLBACK si salió una excepción. No hay commit()
    # explícito que se nos pueda olvidar en una rama del código.
    async with session.begin():
        existing_id = await store.find_document_id(session, source_path)  # 1
        if existing_id is not None:
            raise DuplicateDocumentError(existing_id)

        document = await store.add_document(  # 2
            session,
            source_path=source_path,
            document_type=document_type,
            metadata=document_metadata(budget),
        )

        chunks = chunker.chunk([budget])  # 3

        try:
            # NOTA: el SDK de OpenAI que usa el embedder es síncrono. Llamarlo
            # tal cual dentro de un ``async def`` congelaría el event loop (y con
            # él todas las peticiones) mientras esperamos a la API.
            # ``asyncio.to_thread`` lo ejecuta en un hilo aparte.
            embedded = await asyncio.to_thread(embedder.embed_many, chunks)  # 4
        except Exception as exc:  # noqa: BLE001 — cualquier fallo de la API
            raise EmbeddingFailedError(str(exc)) from exc

        store.add_chunks(session, document.id, embedded)  # 5
    # 6: COMMIT al salir del bloque.

    response = IngestResponse(
        document_id=document.id,
        chunks_created=len(embedded),
        embedding_dimension=len(embedded[0].embedding) if embedded else 0,
        ingestion_time_ms=round((time.perf_counter() - started) * 1000),
    )
    log.info("embeddings_document_persisted", source_path=source_path, **response.model_dump())
    return response
