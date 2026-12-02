"""Contract tests of /embeddings/ingest and /search that need NO database.

NOTA: aquí solo se prueba lo que ocurre ANTES de tocar Postgres: validación
(422) y embedder ausente (500). La sesión de BD se sustituye por un objeto que
revienta si alguien la usa: así el test demuestra que esos caminos no llegan a
la BD. El comportamiento con BD real está en tests/db/.
"""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from app.db.database import get_db_session
from app.dependencies import get_embedder
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.main import app
from tests.embedding_pipeline.fakes import FakeOpenAI, load_sample


class _ExplodingSession:
    def __getattr__(self, name):
        raise AssertionError(f"the database must not be touched (session.{name})")


@pytest.fixture
def client():
    """TestClient with the DB session replaced and the embedder configurable."""
    app.dependency_overrides[get_db_session] = lambda: _ExplodingSession()
    app.dependency_overrides[get_embedder] = lambda: OpenAIEmbedder(FakeOpenAI())
    yield TestClient(app)
    app.dependency_overrides.pop(get_db_session, None)
    app.dependency_overrides.pop(get_embedder, None)


def ingest_body(budget: dict | None = None) -> dict:
    budget = budget or load_sample()[0]
    return {
        "source_path": f"data/budgets_sample.json#{budget['budget_id']}",
        "document_type": "historical_budget",
        "content": budget,
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b["content"]["client_metadata"].update(sector="fintech"),  # fuera del Literal
        lambda b: b["content"].update(components=[]),  # presupuesto sin componentes
        lambda b: b["content"]["components"][0].update(estimated_hours=-5),
        lambda b: b.update(source_path=""),
        lambda b: b.update(document_type="x" * 51),  # no cabe en VARCHAR(50)
        lambda b: b.pop("content"),
        lambda b: b.update(budgets=b.pop("content")),  # contrato viejo de la Sesión 07
    ],
    ids=[
        "unknown_sector",
        "no_components",
        "negative_hours",
        "empty_source_path",
        "document_type_too_long",
        "missing_content",
        "session7_contract",
    ],
)
def test_invalid_ingest_body_is_422(client, mutate):
    body = copy.deepcopy(ingest_body())
    mutate(body)

    assert client.post("/embeddings/ingest", json=body).status_code == 422


@pytest.mark.parametrize(
    "body",
    [{"query": "", "k": 5}, {"query": "api", "k": 0}, {"query": "api", "k": 51}, {"k": 5}],
    ids=["empty_query", "k_zero", "k_too_big", "missing_query"],
)
def test_invalid_search_body_is_422(client, body):
    assert client.post("/search", json=body).status_code == 422


@pytest.mark.parametrize(
    ("path", "body"),
    [("/embeddings/ingest", ingest_body()), ("/search", {"query": "payments", "k": 3})],
    ids=["ingest", "search"],
)
def test_missing_openai_key_returns_generic_500(client, path, body):
    app.dependency_overrides[get_embedder] = lambda: None

    response = client.post(path, json=body)

    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding service is not available."}


def test_search_embedding_failure_is_generic_500(client):
    fake = FakeOpenAI(failures=[RuntimeError("upstream exploded: secret detail")])
    app.dependency_overrides[get_embedder] = lambda: OpenAIEmbedder(fake)

    response = client.post("/search", json={"query": "payments", "k": 3})

    assert response.status_code == 500
    # NOTA: el detalle interno ("secret detail") va al log, nunca al cliente.
    assert response.json() == {"detail": "Failed to embed the query."}


def test_endpoints_are_documented_in_openapi(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "post" in paths["/embeddings/ingest"]
    assert "409" in paths["/embeddings/ingest"]["post"]["responses"]
    assert "post" in paths["/search"]
