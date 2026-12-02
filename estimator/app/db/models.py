"""ORM models for the vector store: ``documents`` 1 ─── N ``chunks``.

NOTA: estos modelos describen el esquema que crea la migración
``alembic/versions/0001_initial_schema.py``. Deben coincidir columna a columna;
``alembic check`` (con la BD migrada) avisa si se desalinean.

Decisiones (defendidas en el README):

- Dos tablas, no una: la metadata del presupuesto se guarda UNA vez en
  ``documents`` y no se repite en cada uno de sus N chunks. ``ON DELETE
  CASCADE`` hace que borrar un documento borre sus chunks sin código extra.
- Columnas tipadas para lo estable (tipo de documento/chunk, fechas) y JSONB
  para lo que el chunker puede enriquecer (sector, tecnologías, horas...).
- ``Vector(1536)`` fijo: es la dimensión de text-embedding-3-small. Cambiarla
  implica re-embeber todo el corpus, así que no es configuración.
- ``embedding`` nullable: deja la puerta abierta a "insertar ahora, embeber
  después". En esta sesión siempre se guardan juntos, en la misma transacción.
- Sin índice vectorial (HNSW/IVFFlat) a propósito: el directo mide el antes y
  el después partiendo de este sequential scan.
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# NOTA: un único sitio para la dimensión; el embedder la valida contra lo que
# devuelve OpenAI y la migración la repite literalmente (las migraciones no
# deben importar código de la app: tienen que seguir valiendo aunque la app cambie).
EMBEDDING_DIM = 1536

# NOTA: tipo de chunk que produce el chunker estructural (1 componente = 1 chunk).
# Es columna tipada e indexada porque más adelante habrá otros tipos (p. ej. un
# chunk resumen por presupuesto) y se filtrará por ella.
BUDGET_COMPONENT = "budget_component"


class Base(DeclarativeBase):
    """Declarative base: every model registers its table in ``Base.metadata``.

    NOTA: Alembic lee ``Base.metadata`` (``target_metadata`` en env.py) para
    comparar modelos y BD en ``alembic check`` / ``--autogenerate``.
    """


class Document(Base):
    """One ingested source (a historical budget), stored once."""

    __tablename__ = "documents"
    __table_args__ = (Index("ix_documents_source_path", "source_path"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    document_type: Mapped[str] = mapped_column(String(50), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # NOTA: ``metadata`` es un nombre reservado en los modelos declarativos de
    # SQLAlchemy (ahí vive Base.metadata). El atributo Python se llama
    # ``metadata_`` y se mapea a la columna "metadata" de la tabla.
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, server_default=text("'{}'::jsonb"), nullable=False
    )

    # NOTA: passive_deletes=True delega el borrado de los hijos en el
    # ON DELETE CASCADE de Postgres, en vez de que el ORM cargue y borre cada chunk.
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(Base):
    """One embeddable fragment of a document, with its vector."""

    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_chunk_type", "chunk_type"),
        # NOTA: GIN indexa cada clave/valor del JSONB: permite filtrar por
        # claves arbitrarias (metadata @> '{"complexity": "high"}') sin migrar.
        Index("ix_chunks_metadata_gin", "metadata", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_type: Mapped[str] = mapped_column(String(50), nullable=False)
    # NOTA: ``content`` es EXACTAMENTE el texto que se embebió (cabecera del
    # presupuesto + detalle del componente). Guardar otro texto rompería la
    # relación "este vector representa este contenido".
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, server_default=text("'{}'::jsonb"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
