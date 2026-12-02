#!/usr/bin/env python3
"""Five semantic searches against the persisted corpus (Session 8).

NOTA: sustituye a compare.py de la Sesión 07. Aquel medía el coseno entre dos
textos sueltos en memoria; este recorre el camino real de RAG por HTTP:

    1. Ingesta (idempotente) de data/budgets_sample.json: un documento por
       presupuesto con POST /embeddings/ingest. Si ya estaba, la API responde
       409 y se cuenta como "ya presente": relanzar el script no duplica nada.
    2. Cinco queries a POST /search, cada una desde un ángulo distinto, y el
       top-5 con chunk_id, distancia (4 decimales), chunk_type y el inicio del
       content.

Uso (con la API levantada: docker compose up -d):

    docker compose run --rm estimator python scripts/query_examples.py
    uv run python scripts/query_examples.py          # desde el host

La URL de la API sale de QUERY_EXAMPLES_BASE_URL si existe; si no, se prueban
http://estimator:8000 (nombre del servicio dentro de la red de compose) y
http://localhost:8000 (desde el host) con GET /health.

Coste: la primera ejecución embebe 52 chunks (~10k tokens, ~0.0002 USD) y
cada ejecución 5 queries cortas.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "budgets_sample.json"
CANDIDATE_BASE_URLS = ("http://estimator:8000", "http://localhost:8000")
TOP_K = 5
PREVIEW_CHARS = 120

# NOTA: las cinco preguntas del enunciado, cada una pone a prueba algo distinto.
QUERIES: list[tuple[str, str]] = [
    (
        "Componente directo conocido (sanity check)",
        "REST API development with JWT authentication for financial sector",
    ),
    (
        "Reformulación semántica (mismo concepto, otro vocabulario)",
        "secure backend service with token-based access control for banking applications",
    ),
    (
        "Dominio distinto (no debería estar en el corpus)",
        "mobile application for restaurant reservations",
    ),
    (
        "Consulta ambigua (sin un match dominante)",
        "integration with external system",
    ),
    (
        "Consulta muy específica (vocabulario técnico preciso)",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]


def resolve_base_url(client: httpx.Client) -> str:
    explicit = os.environ.get("QUERY_EXAMPLES_BASE_URL")
    for base_url in (explicit,) if explicit else CANDIDATE_BASE_URLS:
        try:
            if client.get(f"{base_url}/health").status_code == 200:
                return base_url
        except httpx.TransportError:
            continue
    sys.exit("ERROR: API not reachable. Start it with `docker compose up -d`.")


def source_path(budget: dict) -> str:
    # NOTA: un fichero con 15 presupuestos -> 15 documentos. El "#budget_id"
    # hace único el source_path de cada uno (es la clave del 409).
    return f"data/{CORPUS.name}#{budget['budget_id']}"


def ingest_corpus(client: httpx.Client, base_url: str) -> None:
    budgets = json.loads(CORPUS.read_text())
    created = present = chunks = 0
    for budget in budgets:
        response = client.post(
            f"{base_url}/embeddings/ingest",
            json={
                "source_path": source_path(budget),
                "document_type": "historical_budget",
                "content": budget,
            },
        )
        if response.status_code == 200:
            created += 1
            chunks += response.json()["chunks_created"]
        elif response.status_code == 409:
            present += 1
        else:
            sys.exit(
                f"ERROR ingesting {budget['budget_id']}: {response.status_code} {response.text}"
            )
    print(
        f"Corpus {CORPUS.name}: {len(budgets)} presupuestos -> "
        f"{created} ingestados ({chunks} chunks), {present} ya presentes (409)."
    )


def print_results(index: int, label: str, body: dict) -> None:
    print()
    print(f"[{index}/{len(QUERIES)}] {label}")
    print(f'    query: "{body["query"]}"')
    print(
        f"    search_time_ms: {body['search_time_ms']} "
        f"(embedding {body['embedding_time_ms']} + db {body['db_time_ms']})"
    )
    print(f"    {'chunk_id':>8}  {'distance':>8}  {'chunk_type':<16}  content")
    for hit in body["results"]:
        # NOTA: el content tiene saltos de línea (cabecera + detalle); se
        # aplanan para que cada resultado ocupe una línea en la terminal.
        preview = " ".join(hit["content"].split())[:PREVIEW_CHARS]
        print(
            f"    {hit['chunk_id']:>8}  {hit['distance']:>8.4f}  {hit['chunk_type']:<16}  {preview}"
        )


def main() -> int:
    with httpx.Client(timeout=120.0) as client:
        base_url = resolve_base_url(client)
        print(f"API: {base_url}")
        ingest_corpus(client, base_url)
        for index, (label, query) in enumerate(QUERIES, start=1):
            response = client.post(f"{base_url}/search", json={"query": query, "k": TOP_K})
            response.raise_for_status()
            print_results(index, label, response.json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
