"""Pydantic models for the embedding pipeline (Sessions 7 and 8).

NOTA: el lado de entrada refleja el JSON normalizado de presupuestos históricos
(un presupuesto con su lista de componentes). El lado de salida lleva los chunks
listos para embeber y, una vez embebidos, sus vectores y las estadísticas.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# NOTA: universo cerrado de valores del dataset. Con un Literal, un sector mal
# escrito ("fintech", "Finance") falla con 422 en la puerta en vez de colarse en
# la metadata, donde en la Sesión 08 rompería los filtros sin hacer ruido.
Sector = Literal["finance", "ecommerce", "healthcare", "industrial"]
Complexity = Literal["low", "medium", "high"]


# --------------------------------------------------------------------------- #
# Entrada: presupuestos históricos
# --------------------------------------------------------------------------- #


class ClientMetadata(BaseModel):
    """Who the budget belongs to."""

    name: str = Field(min_length=1, description="Client company name.")
    sector: Sector = Field(description="Client business sector.")
    country: str = Field(min_length=2, description="Country code, e.g. 'ES'.")


class BudgetComponent(BaseModel):
    """One line item of a historical budget. It becomes exactly one chunk."""

    component_id: str = Field(min_length=1, description="Id within the budget, e.g. 'AUTH-001'.")
    name: str = Field(min_length=1, description="Short component name.")
    description: str = Field(min_length=1, description="Detailed description of the work.")
    tech_stack: list[str] = Field(default_factory=list, description="Technologies involved.")
    estimated_hours: int = Field(ge=0, description="Hours estimated for this component.")
    complexity: Complexity = Field(description="Coarse complexity bucket.")
    dependencies: list[str] = Field(
        default_factory=list, description="component_ids this one depends on."
    )


class Budget(BaseModel):
    """A complete historical budget with its components."""

    budget_id: str = Field(min_length=1, description="Budget id, e.g. 'BUD-2024-014'.")
    client_metadata: ClientMetadata
    project_summary: str = Field(min_length=1, description="One-line project summary.")
    main_technology: str = Field(min_length=1, description="Primary stack of the project.")
    year: int = Field(ge=2000, le=2100, description="Year the budget was produced.")
    total_estimated_hours: int = Field(ge=0, description="Sum of component hours, as recorded.")
    # NOTA: un presupuesto sin componentes no produciría ningún chunk; mejor
    # rechazarlo con 422 que devolver un 200 vacío que parezca un éxito.
    components: list[BudgetComponent] = Field(min_length=1, description="Budget line items.")


# --------------------------------------------------------------------------- #
# Salida: chunks y vectores
# --------------------------------------------------------------------------- #


class Chunk(BaseModel):
    """A fragment ready to be embedded.

    NOTA: la separación clave del ejercicio:
      - ``text``     -> lo ÚNICO que se envía al modelo y se convierte en vector.
      - ``metadata`` -> viaja junto al chunk pero NO se embebe; son campos exactos
                        para filtrar (sector = finance, year >= 2024) cuando haya
                        base vectorial. Filtrar por igualdad es trabajo de SQL, no
                        de la similitud semántica.
    """

    chunk_id: str = Field(description="Traceable id: '{budget_id}::{component_id}'.")
    text: str = Field(description="Embeddable text: parent header + component detail.")
    metadata: dict = Field(default_factory=dict, description="Filterable, non-embedded fields.")
    token_count: int = Field(ge=0, description="Tokens of ``text`` according to tiktoken.")


class EmbeddedChunk(Chunk):
    """A :class:`Chunk` with its vector attached (herencia: mismo chunk + embedding)."""

    embedding: list[float] = Field(
        description="Dense vector (1536 floats for text-embedding-3-small)."
    )


# --------------------------------------------------------------------------- #
# Session 8: ingesta persistente y búsqueda
# --------------------------------------------------------------------------- #


class IngestRequest(BaseModel):
    """Body of ``POST /embeddings/ingest``: ONE budget = ONE document.

    NOTA: cambio de contrato respecto a la Sesión 07 (que recibía una lista de
    presupuestos y devolvía los vectores). Ahora cada llamada persiste un único
    documento, identificado por ``source_path``: es la clave con la que se
    detectan duplicados (409) y la que permite saber de dónde salió cada chunk.
    """

    source_path: str = Field(
        min_length=1,
        max_length=500,
        description="Where the document comes from; used to detect duplicates.",
        examples=["data/budgets_sample.json#BUD-2024-001"],
    )
    document_type: str = Field(
        min_length=1,
        max_length=50,  # NOTA: = VARCHAR(50) de la columna; mejor 422 que error de BD
        description="Kind of document, e.g. 'historical_budget'.",
        examples=["historical_budget"],
    )
    # NOTA: el JSON del presupuesto se sigue validando con el modelo Budget de la
    # Sesión 07: un sector desconocido o un presupuesto sin componentes es 422.
    content: Budget = Field(description="The full budget JSON, as the chunker expects it.")


class IngestResponse(BaseModel):
    """Identifiers and metrics of one persisted ingest (no vectors in the response)."""

    document_id: int
    chunks_created: int = Field(ge=0)
    embedding_dimension: int = Field(ge=0)
    ingestion_time_ms: int = Field(ge=0)


class DuplicateDocumentResponse(BaseModel):
    """409 body: the document already exists, and this is its id."""

    detail: str = "Document already ingested"
    document_id: int


class SearchRequest(BaseModel):
    """Body of ``POST /search``."""

    query: str = Field(min_length=1, max_length=2000, description="Free-text query to embed.")
    # NOTA: límite superior para que nadie pida 10.000 filas de golpe; 50 sobra
    # para inspeccionar el ranking a mano.
    k: int = Field(default=5, ge=1, le=50, description="Number of nearest chunks to return.")


class SearchResult(BaseModel):
    """One chunk of the ranking."""

    chunk_id: int = Field(description="Primary key of the row in ``chunks``.")
    document_id: int
    chunk_type: str
    content: str
    distance: float = Field(
        description="Cosine distance (0 = same direction; lower is more similar)."
    )
    metadata: dict


class SearchResponse(BaseModel):
    """Body returned by ``POST /search``.

    NOTA: ``search_time_ms`` es el total (embeber la query + SQL). Se desglosa en
    ``embedding_time_ms`` y ``db_time_ms`` porque lo que el índice HNSW del
    directo va a acelerar es solo la parte de SQL; la llamada a OpenAI no cambia.
    """

    query: str
    k: int
    search_time_ms: int
    embedding_time_ms: int
    db_time_ms: int
    results: list[SearchResult]
