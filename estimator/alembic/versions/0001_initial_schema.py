"""Initial schema: pgvector extension + documents/chunks tables (Session 8).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-02

NOTA: copia literal del esquema del enunciado. Lo que NO hay, a propósito:

- Índice vectorial (HNSW / IVFFlat): el directo mide la búsqueda con sequential
  scan, crea el índice y vuelve a medir.
- UNIQUE en ``documents.source_path``: el enunciado pide un índice normal y el
  duplicado lo detecta la aplicación (409). Esa comprobación "mirar y luego
  insertar" no es segura ante dos ingestas idénticas simultáneas; un UNIQUE lo
  resolvería en la BD. Queda como tema de discusión.

Las migraciones no importan código de la app (p. ej. EMBEDDING_DIM): una
migración describe el esquema tal como era en SU momento y debe seguir
reproduciéndolo igual aunque la app cambie después.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # NOTA: la imagen pgvector/pgvector trae la extensión compilada; esta línea
    # la activa en ESTA base de datos. Tiene que ir antes de crear una columna vector.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("source_path", sa.Text, nullable=False),
        sa.Column("document_type", sa.String(50), nullable=False),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "metadata",
            postgresql.JSONB,
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.create_index("ix_documents_source_path", "documents", ["source_path"])

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column(
            "document_id",
            sa.BigInteger,
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_type", sa.String(50), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        # NOTA: 1536 = dimensión de text-embedding-3-small. Nullable para una
        # futura ingesta "insertar ahora, embeber después".
        sa.Column("embedding", Vector(1536), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB,
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])
    op.create_index("ix_chunks_chunk_type", "chunks", ["chunk_type"])
    op.create_index("ix_chunks_metadata_gin", "chunks", ["metadata"], postgresql_using="gin")


def downgrade() -> None:
    # NOTA: orden inverso: primero la tabla hija (chunks), que depende de documents.
    op.drop_index("ix_chunks_metadata_gin", table_name="chunks")
    op.drop_index("ix_chunks_chunk_type", table_name="chunks")
    op.drop_index("ix_chunks_document_id", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("ix_documents_source_path", table_name="documents")
    op.drop_table("documents")
    # La extensión se deja instalada: es inocua y otras tablas podrían usarla.
