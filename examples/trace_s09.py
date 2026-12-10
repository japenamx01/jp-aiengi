"""Session 09 pre-work — manual trace of a raw transcript through the S08 system.

NOTA: esto es SOLO un script cliente. No añade comportamiento al servicio (ni
reformulación, ni reranking, ni generación): hace las llamadas del trace y
imprime la salida cruda para pegarla en ``arquitectura-actual.md``.

Pasos:
  1. Embeber la transcripción completa con el MISMO módulo que usa el servicio
     (``build_embedder()`` -> ``OpenAIEmbedder``). No hay endpoint que devuelva un
     vector crudo desde la Sesión 08: el embedding ocurre dentro de ``/search``.
  2a. ``POST /search`` con la transcripción completa y k=5 (lo que haría un
      cliente ingenuo).
  2b. Si 2a falla, lo mismo con la transcripción truncada al límite del contrato.
  2c. Distribución de distancias sobre (casi) todo el corpus (k=50) para ver si
      el ranking discrimina o si todo está "igual de lejos".
  2d. Control manual: una query corta escrita A MANO con las peticiones
      concretas del cliente. No es un reformulador; es un experimento para
      separar "el corpus no tiene nada parecido" de "la query es mala".

Uso (desde ``estimator/``, con el stack levantado y el corpus ingerido)::

    uv run python ../examples/trace_s09.py ../examples/transcripts/02_ambiguous.txt
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import httpx

# NOTA: igual que los scripts de estimator/scripts/, añadimos la raíz del
# proyecto al path para importar el módulo de embeddings real del servicio.
ESTIMATOR_ROOT = Path(__file__).resolve().parents[1] / "estimator"
sys.path.insert(0, str(ESTIMATOR_ROOT))
os.chdir(ESTIMATOR_ROOT)  # pydantic-settings lee estimator/.env desde el cwd

from app.dependencies import build_embedder  # noqa: E402

BASE_URL = os.environ.get("ESTIMATOR_BASE_URL", "http://localhost:8000").rstrip("/")
QUERY_MAX_CHARS = 2000  # SearchRequest.query max_length (app/embedding_pipeline/schemas.py)
MANUAL_QUERY = (
    "Tienda online de productos gourmet (conservas, vino, aceite) con catálogo, carrito y "
    "pago con tarjeta, programa de fidelización por puntos, panel de control de pedidos, "
    "ventas y stock, y emails de confirmación de pedido."
)
# NOTA: la misma query en inglés, el idioma del corpus. Si las distancias bajan
# mucho, el techo de similitud se debe al cruce de idiomas ES -> EN.
MANUAL_QUERY_EN = (
    "Online store for gourmet food products (canned goods, wine, olive oil) with catalog, cart "
    "and card payment, loyalty points program, dashboard of orders, sales and stock, and order "
    "confirmation emails."
)
# NOTA: chunks que SÍ cubren peticiones del cliente (panel, emails) pero viven en
# presupuestos de otros sectores. Queremos ver en qué posición quedan.
WATCHED_CHUNKS = (
    "BUD-2024-003::DASH-004",
    "BUD-2024-014::KPI-004",
    "BUD-2024-010::CARE-003",
    "BUD-2024-001::NOTIF-004",
)


def banner(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def step1_embed(text: str) -> list[float]:
    embedder = build_embedder()
    if embedder is None:
        raise SystemExit("ERROR: no OPENAI_API_KEY in estimator/.env")
    # NOTA: embed_one es la misma función que usa /search para embeber la query.
    vector = embedder.embed_one(text)
    norm = math.sqrt(sum(c * c for c in vector))
    banner("STEP 1 — embedding of the full transcript (service embedder module)")
    print(f"chars           : {len(text)}")
    print(f"model           : {embedder.model}")
    print(f"dimensionality  : {len(vector)}")
    print(f"L2 norm         : {norm:.6f}")
    print(f"first component : {vector[0]:.6f}")
    print(f"last component  : {vector[-1]:.6f}")
    print()
    return vector


def post_search(client: httpx.Client, query: str, k: int) -> httpx.Response:
    return client.post(f"{BASE_URL}/search", json={"query": query, "k": k})


def print_ranking(body: dict) -> None:
    print(
        f"search_time_ms={body['search_time_ms']}  embedding_time_ms={body.get('embedding_time_ms')}"
        f"  db_time_ms={body.get('db_time_ms')}  results={len(body['results'])}"
    )
    print(f"  {'#':>2}  {'distance':>8}  {'sim':>6}  {'sector':<11} chunk")
    for rank, hit in enumerate(body["results"], start=1):
        meta = hit.get("metadata") or {}
        print(
            f"  {rank:>2}  {hit['distance']:>8.4f}  {1 - hit['distance']:>6.4f}  "
            f"{str(meta.get('client_sector', '?')):<11} {meta.get('budget_id', '?')}::"
            f"{meta.get('component_id', '?')}"
        )


def main(argv: list[str]) -> int:
    path = Path(argv[1]).resolve() if len(argv) > 1 else None
    if path is None or not path.is_file():
        print("usage: trace_s09.py <transcript.txt>", file=sys.stderr)
        return 1
    text = path.read_text(encoding="utf-8")

    step1_embed(text)

    with httpx.Client(timeout=60.0) as client:
        banner("STEP 2a — POST /search with the FULL transcript, k=5")
        r = post_search(client, text, 5)
        print(f"HTTP {r.status_code}")
        print(json.dumps(r.json(), ensure_ascii=False, indent=2)[:1500])
        print()

        query = text
        if r.status_code == 422:
            # NOTA: truncar es lo que haría un cliente "para que pase la
            # validación"; se queda con el principio (saludos y contexto) y
            # pierde el final de la reunión.
            query = text[:QUERY_MAX_CHARS]
            banner(f"STEP 2b — POST /search with transcript[:{QUERY_MAX_CHARS}], k=5")
            r = post_search(client, query, 5)
            r.raise_for_status()
            body = r.json()
            print_ranking(body)
            print("\n--- raw JSON ---")
            print(json.dumps(body, ensure_ascii=False, indent=2))
            print()

        banner("STEP 2c — distance spread over the corpus (same query, k=50)")
        spread = post_search(client, query, 50).json()["results"]
        distances = [h["distance"] for h in spread]
        by_sector: dict[str, list[float]] = {}
        for h in spread:
            by_sector.setdefault((h.get("metadata") or {}).get("client_sector", "?"), []).append(
                h["distance"]
            )
        print(f"top1={distances[0]:.4f}  top5={distances[4]:.4f}  last={distances[-1]:.4f}")
        print(f"range top1..last = {distances[-1] - distances[0]:.4f}")
        for sector, ds in sorted(by_sector.items()):
            print(
                f"  {sector:<11} n={len(ds):>2}  best={min(ds):.4f}  mean={sum(ds) / len(ds):.4f}"
            )
        ranks = {(h.get("metadata") or {}).get("chunk_key"): i for i, h in enumerate(spread, 1)}
        for key in WATCHED_CHUNKS:
            rank = ranks.get(key)
            dist = f"{spread[rank - 1]['distance']:.4f}" if rank else "-"
            print(f"  watched {key:<26} rank={rank}  distance={dist}")
        print()

        banner("STEP 2d — control: short hand-written query, k=5")
        print(f"query: {MANUAL_QUERY}")
        print_ranking(post_search(client, MANUAL_QUERY, 5).json())
        print()

        banner("STEP 2e — control: the same hand-written query in English, k=5")
        print(f"query: {MANUAL_QUERY_EN}")
        print_ranking(post_search(client, MANUAL_QUERY_EN, 5).json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
