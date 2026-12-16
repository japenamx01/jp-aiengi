"""Unit tests for the switchable retrieval entrypoint (Session 10, steps 2-3).

The store is faked (no Postgres): we assert the orchestration contract — which
branches run, with which filters, how their rankings are fused, and the
soft-fail rule. The SQL itself is exercised against the real DB by the
measurement script.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.dependencies as deps
from app.generation.rag.errors import RetrievalError
from app.generation.rag.retrieval.pipeline import retrieve


class FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _row(chunk_id: int, distance: float, budget_id: str = "BUD-X") -> SimpleNamespace:
    return SimpleNamespace(
        id=chunk_id,
        document_id=chunk_id * 10,
        chunk_type="budget_component",
        content=f"chunk {chunk_id}",
        metadata_={"client_sector": "finance", "year": 2024, "budget_id": budget_id},
        distance=distance,
    )


class FakeStore:
    def __init__(self, vector_rows, lexical_rows, candidates=60, fail=False):
        self.vector_rows = vector_rows
        self.lexical_rows = lexical_rows
        self.candidates = candidates
        self.fail = fail
        self.vector_calls: list[dict] = []
        self.lexical_calls: list[dict] = []

    async def search_filtered(self, session, **kwargs):
        self.vector_calls.append(kwargs)
        if self.fail:
            raise RuntimeError("db down")
        return self.vector_rows, self.candidates

    async def search_lexical(self, session, **kwargs):
        self.lexical_calls.append(kwargs)
        return self.lexical_rows


@pytest.fixture
def wire(monkeypatch):
    sessions_opened = []

    def factory():
        sessions_opened.append(1)
        return FakeSession()

    def _wire(store):
        monkeypatch.setattr(deps, "get_async_session_factory", lambda: factory)
        monkeypatch.setattr(deps, "get_chunk_store", lambda: store)
        return sessions_opened

    return _wire


async def _hybrid(**overrides):
    params = {
        "query_embedding": [0.0] * 1536,
        "query_text": "payments gateway with Stripe",
        "search_mode": "hybrid",
        "top_k": 5,
        "recall_top_k": 50,
    }
    params.update(overrides)
    return await retrieve(**params)


async def test_vector_mode_never_runs_the_lexical_branch(wire):
    store = FakeStore(vector_rows=[_row(1, 0.3), _row(2, 0.4)], lexical_rows=[_row(9, 0.9)])
    wire(store)

    result = await retrieve(
        query_embedding=[0.0] * 1536, query_text="anything", search_mode="vector", top_k=10
    )

    assert [c.id for c in result.chunks] == [1, 2]
    assert store.lexical_calls == []
    assert store.vector_calls[0]["top_k"] == 10  # vector mode recalls exactly top_k


async def test_hybrid_fuses_both_branches_with_rrf(wire):
    # 7 is 2nd in vector and 1st in lexical -> consensus winner.
    # 1 is 1st in vector only; 9 is found ONLY by the lexical branch.
    store = FakeStore(
        vector_rows=[_row(1, 0.30), _row(7, 0.35), _row(3, 0.50)],
        lexical_rows=[_row(7, 0.35), _row(9, 0.80)],
    )
    wire(store)

    result = await _hybrid()

    ids = [c.id for c in result.chunks]
    assert ids[0] == 7
    assert set(ids) == {1, 3, 7, 9}
    assert result.low_confidence is False
    assert result.candidates_evaluated == 60
    # The lexical-only chunk keeps its real cosine distance (no placeholder).
    assert next(c for c in result.chunks if c.id == 9).distance == pytest.approx(0.80)


async def test_hybrid_recalls_wide_and_cuts_to_top_k(wire):
    store = FakeStore(
        vector_rows=[_row(i, 0.1 + i / 100) for i in range(1, 21)],
        lexical_rows=[_row(i, 0.5) for i in range(15, 41)],
    )
    wire(store)

    result = await _hybrid(top_k=5, recall_top_k=50)

    assert len(result.chunks) == 5
    assert store.vector_calls[0]["top_k"] == 50
    assert store.lexical_calls[0]["top_k"] == 50


async def test_both_branches_get_the_same_structural_filters(wire):
    store = FakeStore(vector_rows=[_row(1, 0.3)], lexical_rows=[])
    wire(store)

    await _hybrid(sectors=["finance"], project_year_min=2023, chunk_types=["budget_component"])

    for call in (store.vector_calls[0], store.lexical_calls[0]):
        assert call["sectors"] == ["finance"]
        assert call["project_year_min"] == 2023
        assert call["chunk_types"] == ["budget_component"]
    assert store.lexical_calls[0]["query_text"] == "payments gateway with Stripe"


async def test_each_branch_uses_its_own_session(wire):
    store = FakeStore(vector_rows=[_row(1, 0.3)], lexical_rows=[_row(1, 0.3)])
    sessions_opened = wire(store)

    await _hybrid()

    assert len(sessions_opened) == 2  # one per branch, so they can run in parallel


async def test_soft_fail_when_nothing_is_semantically_close(wire):
    # Lexical matches alone cannot vouch for relevance (OR query, common words).
    store = FakeStore(vector_rows=[], lexical_rows=[_row(9, 0.95), _row(8, 0.97)], candidates=60)
    wire(store)

    result = await _hybrid()

    assert result.low_confidence is True
    assert result.chunks == []
    assert result.candidates_evaluated == 60


async def test_budget_id_is_flattened_from_metadata(wire):
    store = FakeStore(vector_rows=[_row(1, 0.3, budget_id="BUD-2024-009")], lexical_rows=[])
    wire(store)

    result = await _hybrid()

    assert result.chunks[0].budget_id == "BUD-2024-009"


async def test_store_failure_maps_to_retrieval_error(wire):
    wire(FakeStore(vector_rows=[], lexical_rows=[], fail=True))

    with pytest.raises(RetrievalError):
        await _hybrid()


async def test_unknown_mode_is_rejected(wire):
    wire(FakeStore(vector_rows=[], lexical_rows=[]))

    with pytest.raises(ValueError):
        await _hybrid(search_mode="bm25")


def test_request_search_mode_is_optional_and_validated():
    from pydantic import ValidationError

    from app.generation.rag.schemas import RetrievalRequest

    assert RetrievalRequest(query_text="payments gateway project").search_mode is None
    assert RetrievalRequest(query_text="payments gateway project", search_mode="hybrid")
    with pytest.raises(ValidationError):
        RetrievalRequest(query_text="payments gateway project", search_mode="bm25")


# --- Step 3: recall-then-rerank ---------------------------------------------


class FakeReranker:
    """Scores a chunk by a fixed table keyed on its content (higher = better)."""

    def __init__(self, scores_by_content: dict[str, float] | None = None, fail=False):
        self.scores_by_content = scores_by_content or {}
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, documents):
        self.calls.append((query, documents))
        if self.fail:
            raise OSError("model download failed")
        return [self.scores_by_content.get(doc, 0.0) for doc in documents]


@pytest.fixture
def reranker(monkeypatch):
    def _install(fake):
        monkeypatch.setattr(deps, "get_reranker", lambda: fake)
        return fake

    return _install


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
async def test_rerank_recalls_wide_then_keeps_the_cross_encoder_top_k(wire, reranker, mode):
    rows = [_row(i, 0.1 + i / 100) for i in range(1, 21)]
    store = FakeStore(rows, [])
    wire(store)
    # The cross-encoder loves the chunks recall ranked LAST.
    fake = reranker(FakeReranker({"chunk 20": 9.0, "chunk 19": 8.0, "chunk 1": 1.0}))

    result = await _hybrid(search_mode=mode, rerank=True, top_k=3, recall_top_k=20)

    # Recall was widened to recall_top_k, not the final top_k.
    assert store.vector_calls[0]["top_k"] == 20
    assert len(fake.calls[0][1]) == 20
    assert fake.calls[0][0] == "payments gateway with Stripe"
    assert [c.id for c in result.chunks] == [20, 19, 1]
    assert [c.rerank_score for c in result.chunks] == [9.0, 8.0, 1.0]


async def test_no_rerank_keeps_recall_narrow_and_scores_empty(wire, reranker):
    store = FakeStore([_row(i, 0.1 + i / 100) for i in range(1, 21)], [])
    wire(store)
    fake = reranker(FakeReranker())

    result = await _hybrid(search_mode="vector", rerank=False, top_k=3)

    assert store.vector_calls[0]["top_k"] == 3
    assert fake.calls == []
    assert all(c.rerank_score is None for c in result.chunks)


async def test_rerank_ties_keep_recall_order(wire, reranker):
    wire(FakeStore([_row(i, 0.1 + i / 100) for i in range(1, 6)], []))
    reranker(FakeReranker())  # every score 0.0

    result = await _hybrid(search_mode="vector", rerank=True, top_k=3)

    assert [c.id for c in result.chunks] == [1, 2, 3]


async def test_rerank_failure_falls_back_to_recall_order(wire, reranker):
    wire(FakeStore([_row(i, 0.1 + i / 100) for i in range(1, 11)], []))
    reranker(FakeReranker(fail=True))

    result = await _hybrid(search_mode="vector", rerank=True, top_k=3)

    assert [c.id for c in result.chunks] == [1, 2, 3]
    assert all(c.rerank_score is None for c in result.chunks)


async def test_soft_fail_skips_the_reranker(wire, reranker):
    wire(FakeStore([], [_row(7, 0.9)]))
    fake = reranker(FakeReranker())

    result = await _hybrid(rerank=True)

    assert result.low_confidence is True
    assert fake.calls == []


def test_request_rerank_is_optional():
    from app.generation.rag.schemas import RetrievalRequest

    assert RetrievalRequest(query_text="a long enough query").rerank is None
    assert RetrievalRequest(query_text="a long enough query", rerank=True).rerank is True
