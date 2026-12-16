"""Retrieval entrypoint with a switchable search mode (Session 10).

``retrieve()`` is the single function every consumer (API router, stage
endpoints, estimate orchestrator, measurement script) calls. It returns the same
:class:`RetrievalResult` as the Session 9 ``search_chunks``, so switching mode
changes WHAT is retrieved, never the shape of the answer.

* ``search_mode="vector"`` — dense k-NN with the relevance threshold. Exactly the
  Session 9 behaviour (it delegates to ``search_chunks``): config A/C baseline.
* ``search_mode="hybrid"`` — two branches over the same structurally-filtered
  subset, run IN PARALLEL, then fused with Reciprocal Rank Fusion:

    vector branch : top ``recall_top_k`` by cosine distance (under the threshold)
    lexical branch: top ``recall_top_k`` by ts_rank over ``content_tsv`` (OR query)
    fusion        : RRF over the two id rankings -> keep ``top_k``

The cross-encoder reranking stage (step 3) plugs in after this ranking.
"""

from __future__ import annotations

import asyncio
import time
from typing import Literal

import structlog

from app.generation.rag.errors import RetrievalError
from app.generation.rag.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.generation.rag.retriever import row_to_chunk, search_chunks
from app.generation.rag.schemas import RetrievalResult

log = structlog.get_logger()

SearchMode = Literal["vector", "hybrid"]


async def retrieve(
    *,
    query_embedding: list[float],
    query_text: str,
    search_mode: SearchMode = "vector",
    top_k: int = 10,
    distance_threshold: float = 0.6,
    recall_top_k: int = 50,
    rrf_k: int = DEFAULT_RRF_K,
    sectors: list[str] | None = None,
    project_year_min: int | None = None,
    project_year_max: int | None = None,
    chunk_types: list[str] | None = None,
) -> RetrievalResult:
    """Retrieve the ``top_k`` most relevant chunks in the requested mode.

    Parameters
    ----------
    query_embedding:
        Query vector (same embedding model as ingest).
    query_text:
        Raw query text for the lexical branch (ignored in vector mode).
    search_mode:
        ``"vector"`` or ``"hybrid"``.
    top_k, distance_threshold:
        Final size and the cosine-distance relevance floor (vector branch).
    recall_top_k:
        Candidates EACH branch contributes before fusion (hybrid only). Fusion
        can only promote what a branch returned, so this is wider than top_k.
    rrf_k:
        RRF smoothing constant.
    sectors, project_year_min, project_year_max, chunk_types:
        Structural filters, applied identically to both branches.

    Returns
    -------
    RetrievalResult
        Best-first chunks (distance order in vector mode, RRF order in hybrid).
        ``low_confidence`` is True when no chunk crossed the semantic threshold.

    Raises
    ------
    RetrievalError
        If the store cannot be queried.
    """
    filters = {
        "sectors": sectors,
        "project_year_min": project_year_min,
        "project_year_max": project_year_max,
        "chunk_types": chunk_types,
    }
    if search_mode == "vector":
        return await search_chunks(
            query_embedding,
            top_k=top_k,
            distance_threshold=distance_threshold,
            **filters,
        )
    if search_mode != "hybrid":
        raise ValueError(f"Unknown search_mode: {search_mode!r}")

    from app.dependencies import get_async_session_factory, get_chunk_store

    session_factory = get_async_session_factory()
    store = get_chunk_store()
    started = time.perf_counter()

    # Each branch gets its OWN session: an AsyncSession runs one statement at a
    # time, so sharing one would serialise the branches. With two sessions,
    # hybrid latency ~= the slower branch, not the sum of both.
    async def vector_branch():
        async with session_factory() as session:
            return await store.search_filtered(
                session,
                query_vector=query_embedding,
                top_k=recall_top_k,
                distance_threshold=distance_threshold,
                **filters,
            )

    async def lexical_branch():
        async with session_factory() as session:
            return await store.search_lexical(
                session,
                query_text=query_text,
                query_vector=query_embedding,
                top_k=recall_top_k,
                **filters,
            )

    try:
        (vector_rows, candidates_evaluated), lexical_rows = await asyncio.gather(
            vector_branch(), lexical_branch()
        )
    except Exception as exc:  # noqa: BLE001 — DB/connection failure in either branch.
        log.error("rag_hybrid_search_failed", error_type=type(exc).__name__, error=str(exc)[:200])
        raise RetrievalError("Hybrid search query failed.") from exc

    # Soft-fail stays tied to the SEMANTIC floor. The OR lexical query matches any
    # chunk sharing one common word ("platform"), so a lexical hit alone cannot
    # vouch for relevance: if nothing is semantically close, fail softly exactly
    # as vector mode does instead of grounding the estimate on keyword noise.
    if not vector_rows:
        log.info("rag_hybrid_search_soft_fail", lexical_hits=len(lexical_rows))
        return RetrievalResult(
            chunks=[], low_confidence=True, candidates_evaluated=candidates_evaluated
        )

    fused = reciprocal_rank_fusion(
        [[row.id for row in vector_rows], [row.id for row in lexical_rows]],
        k=rrf_k,
    )
    # A chunk found by both branches maps to the same row data; either works.
    rows_by_id = {row.id: row for row in (*lexical_rows, *vector_rows)}
    chunks = [row_to_chunk(rows_by_id[chunk_id]) for chunk_id, _score in fused[:top_k]]

    vector_ids = {row.id for row in vector_rows}
    lexical_ids = {row.id for row in lexical_rows}
    log.info(
        "rag_hybrid_search_done",
        vector_hits=len(vector_rows),
        lexical_hits=len(lexical_rows),
        both_branches=len(vector_ids & lexical_ids),
        lexical_only_in_top_k=sum(1 for c in chunks if c.id not in vector_ids),
        results=len(chunks),
        rrf_k=rrf_k,
        search_time_ms=int((time.perf_counter() - started) * 1000),
    )
    return RetrievalResult(
        chunks=chunks, low_confidence=False, candidates_evaluated=candidates_evaluated
    )
