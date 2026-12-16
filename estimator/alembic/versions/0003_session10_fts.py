"""Session 10 — full-text search column on chunks (lexical branch of hybrid search).

Revision ID: 0003_session10_fts
Revises: 0002_session8_pgvector
Create Date: 2026-12-15 00:00:00

Adds ``chunks.content_tsv``: a STORED generated ``tsvector`` derived from
``content``, plus a GIN index over it. This is the lexical half of hybrid search;
the vector half (``chunks.embedding``) already exists since Session 8.

Why a GENERATED ... STORED column (and not a trigger or app-side code):
Postgres recomputes the tsvector itself on every INSERT/UPDATE of ``content``.
There is no trigger to maintain and no ingestion code path that could forget to
fill it, so the lexical index can never drift from the text it indexes. Existing
rows are backfilled by the ALTER itself.

Why the ``english`` text-search configuration (the statement suggests Spanish):
the shipped corpus (``data/budgets_sample.json``) is written in English
("OAuth 2.0 authentication backend", "Faceted search", ...). The configuration
drives stemming and stop words, so it must match the language of the TEXT, not
of the team: with ``spanish`` the English words would not be stemmed and English
stop words ("with", "and", "for") would be indexed as if they were meaningful.
Proper nouns and acronyms (Stripe, PSD2, HL7/FHIR) pass through almost untouched
under either configuration, which is exactly what the lexical branch is for.
The query side MUST use the same configuration (``websearch_to_tsquery('english',
...)``), otherwise both sides would reduce words to different stems.

Why GIN: it is an inverted index (term -> rows containing it), the structure
``@@`` needs to avoid scanning every row's tsvector.
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0003_session10_fts"
down_revision: Union[str, None] = "0002_session8_pgvector"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Single source of truth inside this migration; the repository query uses the
# same literal (see FTS_CONFIG in app/generation/rag/store/models.py).
FTS_CONFIG = "english"


def upgrade() -> None:
    # Raw DDL: Alembic's add_column can express Computed columns, but the SQL is
    # the clearest statement of what Postgres will do (and what the DBA reviews).
    op.execute(
        "ALTER TABLE chunks ADD COLUMN content_tsv tsvector "
        f"GENERATED ALWAYS AS (to_tsvector('{FTS_CONFIG}', content)) STORED"
    )
    op.create_index(
        "ix_chunks_content_tsv",
        "chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
