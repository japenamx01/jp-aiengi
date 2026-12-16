"""Async data-access layer for the vector store.

The store never opens or commits sessions: the caller (ingest service,
retriever) owns the ``AsyncSession`` so a whole ingest — duplicate check,
document row, chunk rows — fits in ONE transaction. A failure anywhere rolls
everything back and leaves no orphan ``documents`` row.
"""

from __future__ import annotations

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import Integer, Row, cast, func, literal, literal_column, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from app.generation.rag.schemas import EmbeddedChunk
from app.generation.rag.store.models import (
    EMBEDDING_DIMENSIONS,
    FTS_CONFIG,
    ChunkRow,
    DocumentRow,
)

# The structural chunker emits one chunk per budget component; the vocabulary
# is queryable thanks to the index on ``chunk_type`` (live-session filters).
BUDGET_COMPONENT = "budget_component"


class ChunkStore:
    """CRUD + similarity search over ``documents``/``chunks``."""

    async def find_document_id(self, session: AsyncSession, source_path: str) -> int | None:
        """Return the id of the document already ingested from ``source_path``,
        or ``None``. Backs the application-level 409 duplicate guard."""
        stmt = select(DocumentRow.id).where(DocumentRow.source_path == source_path)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def persist_document_with_chunks(
        self,
        session: AsyncSession,
        *,
        source_path: str,
        document_type: str,
        doc_metadata: dict,
        embedded_chunks: list[EmbeddedChunk],
        chunk_type: str = BUDGET_COMPONENT,
    ) -> int:
        """Insert the document row plus all its chunk rows. No commit here —
        the caller's transaction decides when (and whether) anything lands.

        ``chunk_type`` is stamped on every chunk (filterable column); it
        defaults to ``budget_component`` so existing callers are unaffected."""
        document = DocumentRow(
            source_path=source_path,
            document_type=document_type,
            metadata_=doc_metadata,
        )
        session.add(document)
        await session.flush()  # assigns document.id without committing

        session.add_all(
            ChunkRow(
                document_id=document.id,
                chunk_type=chunk_type,
                content=chunk.text,
                embedding=chunk.embedding,
                metadata_=chunk.metadata,
            )
            for chunk in embedded_chunks
        )
        return document.id

    async def search(
        self, session: AsyncSession, *, query_vector: list[float], k: int
    ) -> list[Row]:
        """k nearest chunks by cosine distance (``<=>``), sequential scan.

        Cosine over L2/inner product: OpenAI embeddings are normalized so the
        ranking would be equivalent, but cosine keeps us aligned with the RAG
        literature AND with the ``vector_cosine_ops`` operator class of the
        HNSW index the live session adds — operator/index mismatch makes
        Postgres silently ignore the index.
        """
        # distance = ChunkRow.embedding.cosine_distance(query_vector)
        distance = cast(ChunkRow.embedding, HALFVEC(EMBEDDING_DIMENSIONS)).cosine_distance(
            query_vector
        )
        stmt = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                distance.label("distance"),
            )
            .order_by(distance)
            .limit(k)
        )
        return list((await session.execute(stmt)).all())

    async def search_filtered(
        self,
        session: AsyncSession,
        *,
        query_vector: list[float],
        top_k: int = 10,
        distance_threshold: float = 0.6,
        sectors: list[str] | None = None,
        project_year_min: int | None = None,
        project_year_max: int | None = None,
        chunk_types: list[str] | None = None,
    ) -> tuple[list[Row], int]:
        """k-NN search with structural pre-filtering and a relevance threshold.

        Session 9 retrieval. Structural filters (sector / project year / chunk
        type) narrow the candidate space BEFORE the vector ranking — the metadata
        is persisted in JSONB (``client_sector``, ``year``) and the ``chunk_type``
        column. Each filter follows the ``(:filter IS NULL OR …)`` pattern: a
        ``None`` filter simply does not apply. The distance threshold then drops
        chunks that are not actually close (no "confidently retrieving garbage").

        Returns
        -------
        tuple[list[Row], int]
            ``(rows, candidates_evaluated)`` where ``rows`` are the top-k chunks
            under the threshold (ascending distance) and ``candidates_evaluated``
            is how many chunks matched the structural filters before the
            threshold/limit were applied.
        """
        structural_filters = _structural_filters(
            sectors=sectors,
            project_year_min=project_year_min,
            project_year_max=project_year_max,
            chunk_types=chunk_types,
        )
        distance = _cosine_distance(query_vector)

        count_stmt = select(func.count()).select_from(ChunkRow).where(*structural_filters)
        candidates_evaluated = int((await session.execute(count_stmt)).scalar_one())

        stmt = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                distance.label("distance"),
            )
            .where(*structural_filters)
            .where(distance <= distance_threshold)
            .order_by(distance)
            .limit(top_k)
        )
        rows = list((await session.execute(stmt)).all())
        return rows, candidates_evaluated

    async def search_lexical(
        self,
        session: AsyncSession,
        *,
        query_text: str,
        query_vector: list[float],
        top_k: int = 50,
        sectors: list[str] | None = None,
        project_year_min: int | None = None,
        project_year_max: int | None = None,
        chunk_types: list[str] | None = None,
    ) -> list[Row]:
        """Keyword (full-text) search over ``chunks.content_tsv`` (Session 10).

        The lexical branch of hybrid search. It honours the SAME structural
        filters as :meth:`search_filtered` so both branches rank the same subset
        of the corpus; otherwise fusion would mix candidates from different
        populations.

        Ranking is ``ts_rank`` (term frequency; no IDF, so it is cruder than
        BM25). Fusion only uses the ORDER of this ranking, never its scores.

        There is no distance threshold here: lexical relevance has nothing to do
        with cosine distance. The cosine distance of each hit is still computed
        (cheap, the query vector is at hand) so every returned chunk carries a real
        ``distance`` instead of a placeholder.

        Returns
        -------
        list[Row]
            Matching chunks ordered by ``lexical_rank`` descending (best first),
            at most ``top_k``. Empty when no chunk shares a term with the query.
        """
        tsquery = _or_tsquery(query_text)
        lexical_rank = func.ts_rank(ChunkRow.content_tsv, tsquery)
        stmt = (
            select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.chunk_type,
                ChunkRow.content,
                ChunkRow.metadata_,
                _cosine_distance(query_vector).label("distance"),
                lexical_rank.label("lexical_rank"),
            )
            .where(
                *_structural_filters(
                    sectors=sectors,
                    project_year_min=project_year_min,
                    project_year_max=project_year_max,
                    chunk_types=chunk_types,
                )
            )
            .where(ChunkRow.content_tsv.op("@@")(tsquery))
            .order_by(lexical_rank.desc(), ChunkRow.id)
            .limit(top_k)
        )
        return list((await session.execute(stmt)).all())


def _structural_filters(
    *,
    sectors: list[str] | None,
    project_year_min: int | None,
    project_year_max: int | None,
    chunk_types: list[str] | None,
) -> list:
    """WHERE clauses shared by the vector and lexical branches.

    Each filter applies only when given (``None``/empty = do not filter on that
    axis). Sector and year live in the JSONB metadata; chunk type is a column.
    """
    sector_col = ChunkRow.metadata_["client_sector"].astext
    year_col = cast(ChunkRow.metadata_["year"].astext, Integer)

    filters = []
    if sectors:
        filters.append(sector_col.in_(sectors))
    if project_year_min is not None:
        filters.append(year_col >= project_year_min)
    if project_year_max is not None:
        filters.append(year_col <= project_year_max)
    if chunk_types:
        filters.append(ChunkRow.chunk_type.in_(chunk_types))
    return filters


def _cosine_distance(query_vector: list[float]):
    """Cosine distance against the stored embedding, computed as halfvec.

    Same expression the Session 9 vector search already used; extracted so both
    branches compute it identically. Lower = more similar.
    """
    return cast(ChunkRow.embedding, HALFVEC(EMBEDDING_DIMENSIONS)).cosine_distance(query_vector)


def _or_tsquery(query_text: str):
    """Build an OR-tsquery from the query text, normalised by Postgres itself.

    Why not ``websearch_to_tsquery``/``plainto_tsquery``: both AND every term, so
    a project description ("telemedicine platform ... HL7/FHIR ... clinical
    records") matches NO chunk (no fragment contains every word). With OR, any
    shared term makes a chunk a candidate and ``ts_rank`` rewards chunks that
    share more of them.

    Why build it in SQL and not by splitting words in Python: ``to_tsvector`` of
    the query uses the SAME parser + config as the indexed column. "HL7/FHIR" is
    tokenised as ONE lexeme ``'hl7/fhir'``; a Python split into ``hl7 | fhir``
    would miss it. Stop words are dropped and words are stemmed exactly as in the
    documents, so both sides speak the same lexeme vocabulary.

    The resulting SQL is::

        (SELECT string_agg(quote_literal(lexeme), ' | ')
           FROM unnest(tsvector_to_array(to_tsvector('english', :query_text))) AS lexeme
        )::tsquery

    Lexemes are quoted so tokens with ``/`` or ``.`` parse as literals. If every
    word is a stop word the aggregate is NULL and the branch matches nothing.
    """
    config = literal_column(f"'{FTS_CONFIG}'::regconfig")
    # column_valued -> ``FROM unnest(...) AS lexeme``: each row is one lexeme.
    lexeme = func.unnest(
        func.tsvector_to_array(func.to_tsvector(config, literal(query_text)))
    ).column_valued("lexeme")
    or_expression = select(
        func.string_agg(func.quote_literal(lexeme), literal(" | "))
    ).scalar_subquery()
    return cast(or_expression, TSQUERY)
