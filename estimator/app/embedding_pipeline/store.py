"""Data access for the vector store: ``documents`` and ``chunks`` (Session 8).

NOTA: estas funciones NUNCA abren ni confirman transacciones: reciben la
``AsyncSession`` del llamador. Así la ingesta entera (comprobar duplicado,
insertar documento, insertar chunks) cabe en UNA transacción que decide el
servicio (ingest.py): o se guarda todo o no se guarda nada.
"""

from __future__ import annotations

from sqlalchemy import Row, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import BUDGET_COMPONENT, Chunk, Document
from app.embedding_pipeline.schemas import EmbeddedChunk


async def find_document_id(session: AsyncSession, source_path: str) -> int | None:
    """Id of the document already ingested from ``source_path``, or ``None``."""
    stmt = select(Document.id).where(Document.source_path == source_path)
    # NOTA: scalars().first() y no scalar_one_or_none(): si por una carrera
    # existieran dos filas (no hay UNIQUE), no queremos que esto explote.
    return (await session.scalars(stmt)).first()


async def add_document(
    session: AsyncSession, *, source_path: str, document_type: str, metadata: dict
) -> Document:
    """Insert the document row and get its id, without committing.

    NOTA: ``flush`` envía el INSERT a Postgres DENTRO de la transacción abierta:
    la BD asigna el id (BIGSERIAL) y los chunks ya pueden apuntar a él con su
    foreign key. Si después algo falla, el rollback deshace también este INSERT.
    """
    document = Document(source_path=source_path, document_type=document_type, metadata_=metadata)
    session.add(document)
    await session.flush()
    return document


def add_chunks(session: AsyncSession, document_id: int, embedded: list[EmbeddedChunk]) -> None:
    """Queue one ``chunks`` row per embedded chunk (sent on flush/commit).

    NOTA: ``add_all`` solo registra los objetos en la sesión; SQLAlchemy los
    inserta todos juntos al hacer commit (en lotes, no una ida y vuelta por fila).
    """
    session.add_all(
        Chunk(
            document_id=document_id,
            chunk_type=BUDGET_COMPONENT,
            content=chunk.text,
            embedding=chunk.embedding,
            # NOTA: guardamos también el id legible de la Sesión 07
            # ("BUD-2024-001::AUTH-001") y los tokens: el id numérico de la tabla
            # no dice de qué componente salió el chunk.
            metadata_={
                **chunk.metadata,
                "chunk_key": chunk.chunk_id,
                "token_count": chunk.token_count,
            },
        )
        for chunk in embedded
    )


async def search_chunks(session: AsyncSession, query_vector: list[float], k: int) -> list[Row]:
    """The ``k`` chunks closest to ``query_vector`` by cosine distance.

    NOTA: ``cosine_distance`` es el operador ``<=>`` de pgvector. SQL generado:

        SELECT id, document_id, chunk_type, content, metadata,
               embedding <=> :query_vector AS distance
        FROM chunks
        ORDER BY embedding <=> :query_vector
        LIMIT :k

    - Por qué coseno: los embeddings de OpenAI vienen normalizados (norma 1), así
      que coseno e inner product (``<#>``) ordenan igual; coseno es la convención
      de RAG y será la operator class del índice HNSW (``vector_cosine_ops``) del
      directo. Si el operador de la query y la del índice no coinciden, Postgres
      ignora el índice SIN avisar y vuelve al sequential scan.
    - Sin índice vectorial todavía: esto es un sequential scan, calcula la
      distancia contra TODAS las filas. Para cientos de chunks es aceptable.
    - Sin WHERE (filtros por metadata llegan en el directo). Un chunk con
      embedding NULL daría distancia NULL, que en orden ASC va al final: nunca
      desplazaría a un resultado real. En esta sesión no se escriben NULL.
    """
    distance = Chunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_type,
            Chunk.content,
            Chunk.metadata_,
            distance.label("distance"),
        )
        .order_by(distance)
        .limit(k)
    )
    return list((await session.execute(stmt)).all())
