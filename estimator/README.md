# Estimator CAG - Servicio de Estimacion de Software con IA

Servicio de estimacion de proyectos de software impulsado por IA, utilizando una arquitectura **Cache Augmented Generation (CAG)**.

## Que es CAG y por que lo usamos

CAG (Cache Augmented Generation) es un patron de arquitectura donde el contexto relevante se inyecta directamente en el prompt del LLM como texto estatico. En esta fase del proyecto, las estimaciones de referencia se incluyen como ejemplos dentro del prompt del sistema, sin necesidad de una base de datos vectorial ni busqueda semantica.

Este enfoque es ideal para empezar porque:
- Es simple de implementar y depurar
- No requiere infraestructura adicional (ni embeddings, ni vector stores)
- Funciona bien cuando el volumen de contexto es manejable (pocos ejemplos)

En modulos posteriores del master, este servicio evolucionara a una arquitectura **RAG** (Retrieval Augmented Generation) con base de datos vectorial para manejar un volumen mayor de ejemplos.

## Requisitos previos

- **Docker** y **Docker Compose** instalados
- Una **API key** de OpenAI o Anthropic
- Python **NO** es necesario localmente — todo se ejecuta dentro del contenedor

## Inicio rapido con Docker (recomendado)

1. Clonar el repositorio y entrar al directorio:
   ```bash
   cd estimator
   ```

2. Copiar el archivo de variables de entorno y configurar las API keys:
   ```bash
   cp .env.example .env
   # Editar .env y poner tu API key real
   ```

3. Construir y levantar el servicio:
   ```bash
   docker compose up --build
   ```

4. La UI de Streamlit queda en `http://localhost:8501` (paginas *Conversation* y *Quick estimate*) y la API en `http://localhost:8000`

## Alternativa: ejecucion local sin Docker

```bash
uv sync
# Configurar .env con tus API keys
uv run uvicorn app.main:app --reload
```

## Ejecutar los tests

```bash
cd estimator
uv sync                                   # instala tambien pytest, ruff y fakeredis
uv run pytest                             # suite completa (~0.4 s, sin llamadas a APIs)
uv run pytest tests/prompts -v            # solo los tests de templates
uv run pytest tests/test_session_endpoints.py -v   # los tests de integracion de la sesion 5
uv run pytest tests/db -v                 # sesion 8: Postgres real (docker compose up -d postgres)
uv run ruff check .                       # lint
```

Ningun test llama a OpenAI ni a Anthropic: el wrapper se sustituye por un stub y Redis
por `fakeredis`, asi que la suite corre igual sin API keys. Los tests de `tests/db/` usan el
Postgres de compose en una BD aparte (`estimator_test`, creada y migrada con Alembic) y se
saltan si Postgres no responde.

## Probar el servicio

```bash
curl -X POST "http://localhost:8000/api/v1/estimate?prompt_version=v1" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "App movil para que los socios de un club de padel reserven pistas, paguen con tarjeta y reciban recordatorios.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table"
  }'
```

Respuesta: `{"text": "...", "prompt_version": "v1", "model": ..., "usage": {...}, ...}`.

## Estructura del proyecto

```
estimator/
├── app/
│   ├── main.py                  # Aplicacion FastAPI, health check, CORS
│   ├── config.py                # Configuracion con Pydantic Settings (incluye MAX_TURNS)
│   ├── dependencies.py          # Singletons: cache Redis, LLMWrapper, SessionStore,
│   │                            #   chunker y embedder (Depends)
│   ├── db/                      # Sesion 8: engine async (asyncpg) y modelos Document/Chunk
│   ├── embedding_pipeline/      # Sesion 7-8: JSON -> chunks -> vectores -> pgvector
│   │   ├── schemas.py           # Budget/Chunk + contratos de ingest y search
│   │   ├── chunker.py           # JSONStructuralChunker: 1 componente = 1 chunk + cabecera
│   │   ├── embedder.py          # OpenAIEmbedder: lotes de 100, backoff, coste
│   │   ├── ingest.py            # Ingesta en una transaccion (409 duplicado, rollback)
│   │   ├── store.py             # SQL: insertar documento/chunks, buscar por <=>
│   │   ├── router.py            # POST /embeddings/ingest y POST /search
│   │   └── SANITY_CHECK.md      # Sesion 7: 3 parejas + experimento de la cabecera
│   ├── routers/
│   │   ├── estimations.py       # POST /estimate, POST /estimate/stream (SSE),
│   │   │                        #   POST /prompt/preview y GET /prompts/versions
│   │   └── sessions.py          # POST /sessions, GET /sessions/{id},
│   │                            #   POST /sessions/{id}/estimate (multipart + adjuntos)
│   ├── prompts/
│   │   ├── loader.py            # render_estimation_prompt / render_session_prompt /
│   │   │                        #   render_extraction_prompt -> (system, user)
│   │   ├── estimation/
│   │   │   ├── v1/              # system.j2, user.j2, examples.j2
│   │   │   ├── v2/              # Igual que v1 con tono orientado a cliente
│   │   │   └── v3/              # v2 + <project_metadata> + adjuntos (conversacion)
│   │   └── extraction/
│   │       └── v1/              # Prompt del LLM extractor de project_metadata (JSON)
│   ├── services/
│   │   ├── llm_wrapper.py       # LiteLLM Router: fallback, cache, coste, streaming
│   │   │                        #   y complete_messages() para el historial
│   │   ├── cache.py             # Cache exact-match en Redis
│   │   ├── sessions.py          # ConversationHistory (ventana), ProjectMetadata,
│   │   │                        #   Session y SessionStore (dict en memoria)
│   │   ├── attachments.py       # Extraccion local de texto: pypdf y python-docx
│   │   └── metadata_extractor.py  # Segunda llamada al LLM -> ProjectMetadata
│   └── schemas/
│       ├── estimation.py        # Contrato tipado: enums, EstimationRequest/Response
│       └── session.py           # SessionTurn, SessionEstimateResponse, SessionState
├── ui/
│   ├── common.py                # URL de la API, etiquetas y bloques del sidebar
│   ├── conversation.py          # Pagina de conversacion (sesion 5)
│   └── quick_estimate.py        # Formulario tipado de la sesion 4 (streaming opcional)
├── tests/
│   ├── conftest.py              # Fixture compartida (TestClient de FastAPI)
│   ├── helpers.py               # Genera PDF y .docx en memoria para los tests
│   ├── prompts/
│   │   ├── test_estimation_v1.py  # Tests del template v1 (sin LLM)
│   │   ├── test_estimation_v2.py  # Diferencias deliberadas de v2
│   │   └── test_estimation_v3.py  # Bloque <project_metadata> y separadores de adjuntos
│   ├── embedding_pipeline/      # Sesion 7: chunker, embedder (cliente falso), endpoint, coseno
│   ├── test_health.py           # Health check
│   ├── test_estimate_endpoint.py  # POST /estimate, versiones, validacion, preview
│   ├── test_estimate_stream.py  # Streaming SSE y evento metrics
│   ├── test_session_endpoints.py  # Integracion de la sesion 5 (httpx.AsyncClient)
│   ├── test_sessions.py         # Ventana deslizante y merge de la memoria
│   ├── test_attachments.py      # Extraccion de PDF/Word, limites y errores
│   ├── test_metadata_extractor.py  # Parseo del JSON y tolerancia a fallos
│   ├── test_llm_wrapper.py      # Fallback del Router, cache, coste y metricas
│   └── test_cache.py            # Cache Redis (fakeredis)
├── assets/
│   ├── session4-form.png        # Captura de la interfaz de la sesion 4
│   └── session5-conversation.png  # Conversacion de 3 turnos con la memoria visible
├── scripts/
│   ├── query_examples.py        # Sesion 8: ingesta del sample + 5 busquedas (output_examples.txt)
│   ├── preview_chunks.py        # Ver chunks y tokens sin llamar a OpenAI
│   └── header_effect.py         # Cuanto aporta la cabecera de contexto
├── data/
│   └── budgets_sample.json      # 15 presupuestos normalizados (52 componentes)
├── alembic/                     # Sesion 8: env.py async + versions/0001_initial_schema.py
├── alembic.ini
├── output_examples.txt          # Sesion 8: salida de query_examples.py
├── streamlit_app.py             # Punto de entrada: st.navigation con las dos paginas
├── Dockerfile                   # Build multi-stage con uv (API y Streamlit)
├── docker-compose.yml           # API, Streamlit y Redis para desarrollo local
├── .env.example                 # Variables de entorno de referencia
└── pyproject.toml               # Dependencias y configuracion
```

## Documentacion interactiva

Con el servicio corriendo, accede a la documentacion Swagger UI en:

- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

## Sesion 8 — pgvector: persistir embeddings y busqueda semantica

El pipeline de la sesion 7 ya no devuelve los vectores por HTTP: los guarda en PostgreSQL +
pgvector y `POST /search` busca los chunks mas cercanos a una pregunta con SQL. Es la "R" de
RAG; la generacion con esos chunks llega en el modulo 4.

```
POST /embeddings/ingest {source_path, document_type, content}
  └─ 1 transaccion: ¿duplicado? (409) → INSERT documents → chunker → embeddings (1 lote)
                    → add_all(chunks) → COMMIT   (si OpenAI falla: ROLLBACK, nada huerfano)
POST /search {query, k}
  └─ embed(query) → SELECT ... ORDER BY embedding <=> :q LIMIT k   (sequential scan)
```

### Puesta en marcha

```bash
docker compose up -d --build                                       # API + postgres + redis + UI
docker compose run --rm estimator alembic upgrade head             # crea extension, tablas e indices
docker compose run --rm estimator python scripts/query_examples.py # ingesta + 5 queries
docker compose exec postgres psql -U estimator -d estimator        # mirar las tablas a mano
```

El enunciado llama `ai_service` al servicio; aqui es `estimator` (el nombre que ya tenia). El
script vive en `scripts/` como los de la sesion 7, y su salida contra el sample (15
presupuestos, 52 chunks) esta en [`output_examples.txt`](output_examples.txt).

| Pieza | Archivo |
|---|---|
| Postgres 16 + pgvector | `docker-compose.yml` (servicio `postgres`, volumen `postgres_data`, healthcheck) |
| Migraciones | `alembic.ini`, `alembic/env.py` (async, URL desde `DATABASE_URL`, tipo `vector` registrado), `alembic/versions/0001_initial_schema.py` |
| Modelos y conexion | `app/db/models.py` (`Document`, `Chunk`), `app/db/database.py` (engine async, `get_db_session`) |
| Ingesta y busqueda | `app/embedding_pipeline/ingest.py` (la transaccion), `store.py` (el SQL), `router.py` (HTTP) |
| Tests | `tests/db/` contra Postgres real en la BD `estimator_test` (se saltan sin BD); `tests/embedding_pipeline/test_ingest_endpoint.py` sin BD |

### Decisiones del esquema

**(a) Dos tablas y no una.** Un presupuesto produce N chunks. Con una sola tabla, la metadata
del presupuesto (sector, ano, tecnologia, resumen) se repetiria en cada una de sus N filas:
actualizarla obliga a tocar N filas a la vez y nada impide que diverjan. Con `documents` 1→N
`chunks` cada dato vive una vez, la foreign key impide chunks sin documento y
`ON DELETE CASCADE` borra los chunks al borrar su presupuesto, sin codigo de aplicacion.
`source_path` en `documents` es ademas la clave del 409: relanzar la ingesta no duplica nada.

**(b) Metadata en JSONB y no en columnas.** Lo estable y que siempre se consulta va en
columnas tipadas (`document_type`, `chunk_type`, fechas), con indices B-tree normales. Lo
que el chunker puede enriquecer (sector, tecnologias, horas, complejidad, `chunk_key`) va en
`metadata JSONB`: anadir un campo nuevo no exige una migracion, y el indice GIN permite
filtrar por cualquier clave (`metadata @> '{"complexity": "high"}'`). Guardar todo en JSONB
perderia tipos e indices; crear una columna por cada campo convertiria cada cambio del
pipeline en una migracion.

**(c) `cosine_distance` (`<=>`) y no L2 ni inner product.** Los embeddings de OpenAI estan
normalizados (norma 1), asi que coseno e inner product (`<#>`) dan exactamente el mismo
orden; L2 (`<->`) mide tambien la longitud, que en texto no aporta significado. Elegimos
coseno por tres motivos: es la convencion de la literatura RAG, sigue siendo correcto si
manana cambiamos a un modelo que no normaliza, y el indice HNSW del directo se creara con
`vector_cosine_ops`. El operador de la query y la operator class del indice deben
coincidir: si no, Postgres ignora el indice sin avisar y vuelve al sequential scan.

**(d) Por que todavia no hay indice vectorial.** Con 52 chunks el sequential scan calcula
las 52 distancias en ~1 ms (`EXPLAIN ANALYZE` muestra `Seq Scan on chunks`). Es la linea
base: en el directo se crea el HNSW y se mide el antes y el despues, algo imposible si el
indice ya existiera. Ademas, HNSW e IVFFlat son aproximados (pueden perder vecinos
reales): aqui el resultado es exacto y sirve de referencia. En `/search`,
`search_time_ms` se desglosa en `embedding_time_ms` (~200-300 ms de OpenAI) y `db_time_ms`
(~5 ms): el indice solo podra mejorar la segunda parte.

Otras decisiones menores: `vector(1536)` fijo (cambiar de modelo obliga a re-embeber todo);
`embedding` nullable (para una futura ingesta asincrona); en `documents.metadata` no se guarda
el nombre del cliente (PII, sesion 6); `source_path` tiene indice normal y no UNIQUE, como
pide el enunciado, asi que dos ingestas identicas simultaneas podrian colarse (un UNIQUE lo
cerraria en la BD).

### Lo que muestran las 5 queries

- **Directa** y **reformulada** devuelven los mismos 4 chunks del presupuesto de banca movil
  (0.41 y 0.41): el modelo capta "token-based access control for banking" ≈ "JWT for
  financial sector" sin compartir palabras.
- **Fuera de dominio** (restaurantes): lo mas cercano es una app de reparto con reserva de
  franjas (0.57). Siempre hay un top-k aunque no haya nada relevante: hara falta un umbral
  de distancia (sesion 9).
- **Ambigua**: distancias apelotonadas (0.598-0.620) entre sectores distintos, sin un ganador.
- **Muy especifica** (monolito → microservicios con Kubernetes): el sample no tiene ese
  proyecto y todas las distancias son las mas altas de las cinco (≥0.67).

### Fuera de scope (se ve en el directo)

Indices HNSW/IVFFlat, filtros por metadata en la busqueda, busqueda hibrida (full-text +
vector) y tuning (`shared_buffers`, `maintenance_work_mem`, `ef_search`).

## Sesion 7 — Pipeline minimo de embeddings y chunking

> **Nota (sesion 8):** el contrato de `POST /embeddings/ingest` descrito aqui (lista de
> `budgets` y vectores en la respuesta) ya no existe: ahora persiste un presupuesto por
> llamada (ver sesion 8). `compare.py` se sustituyo por `scripts/query_examples.py`; la
> funcion coseno sigue en `scripts/header_effect.py`.

Primer paso del CAG hacia la busqueda semantica (RAG): convertir los presupuestos
historicos en JSON en vectores. **No se persiste nada**: los vectores se generan en
memoria y se devuelven por HTTP. pgvector y la busqueda llegan en la Sesion 08.

```
budgets_sample.json ──► IngestRequest ──► JSONStructuralChunker ──► OpenAIEmbedder ──► IngestResponse
  (15 presupuestos)     (valida Pydantic)   (1 componente = 1 chunk    (lotes de 100,     (52 vectores de 1536
                                             + cabecera del padre)      reintentos)        dims + stats/coste)
```

### Piezas

| Pieza | Archivo | Que hace |
|---|---|---|
| Contrato de datos | `app/embedding_pipeline/schemas.py` | `Budget`/`BudgetComponent` de entrada (`sector` y `complexity` como `Literal` cerrado: un valor raro da 422), `Chunk`/`EmbeddedChunk`/`IngestResponse` de salida. |
| Chunker estructural | `app/embedding_pipeline/chunker.py` | Un componente = un chunk, sin overlap ni cortes por tamano. Antepone la cabecera del presupuesto padre y cuenta tokens con `tiktoken`. |
| Embedder | `app/embedding_pipeline/embedder.py` | `text-embedding-3-small` (1536 dims) en lotes de 100, backoff 1s/2s/4s solo ante `RateLimitError`, un log `embedding_batch_done` por lote y el coste (0.02 USD por 1M tokens, constante del modulo). |
| Endpoint | `app/embedding_pipeline/router.py` | `POST /embeddings/ingest`: orquesta chunk → embed → stats. |
| Sanity check | `scripts/compare.py` + `app/embedding_pipeline/SANITY_CHECK.md` | Coseno entre dos textos, calculada a mano con `math` (sin numpy). Resultados de las 3 parejas del enunciado. |
| Extras didacticos | `scripts/preview_chunks.py`, `scripts/header_effect.py` | Ver los chunks y sus tokens sin coste. Medir con numeros cuanto aporta la cabecera de contexto. |

### Que se embebe y que no

Este es el texto de un chunk tal cual se envia al modelo (`uv run python scripts/preview_chunks.py`):

```
[Project: Mobile banking API with OAuth 2.0 authentication and PSD2 compliance]
[Client sector: finance | Year: 2024 | Main tech: ruby_on_rails]

Component: OAuth 2.0 authentication backend
Description: Implementation of OAuth 2.0 flows (authorization code, refresh token) with ...
Tech stack: ruby_on_rails, postgresql, redis
Complexity: high
Estimated hours: 120
```

La `metadata` viaja con el chunk pero **no** se embebe: `budget_id`, `component_id`,
`client_sector`, `main_technology`, `year`, `complexity` y `estimated_hours`. Son campos
exactos para filtrar en la Sesion 08 (`WHERE client_sector = 'finance'`). El vector capta
el significado y la metadata sirve para filtrar por igualdad. El `chunk_id`
(`BUD-2024-001::AUTH-001`) permite rastrear de donde salio cada vector.

### Decisiones y su porque

| Decision | Por que |
|---|---|
| Chunking estructural (1 componente = 1 chunk) | El JSON ya trae unidades de significado completas; el mayor chunk del sample tiene 106 tokens, muy lejos del limite de 8191. |
| Cabecera de contexto | Sin ella, componentes parecidos de sectores distintos se confunden. Ver el experimento en `SANITY_CHECK.md`: en un caso, sin cabecera gana el componente equivocado. |
| Lotes de 100 | El endpoint acepta listas: los 52 chunks salen en 1 llamada HTTP, no en 52. |
| Reintentos solo ante 429 | Un rate limit se resuelve esperando; una clave invalida no. Los reintentos internos del SDK estan apagados (`max_retries=0`) para que haya un solo sitio que reintenta. |
| SDK de OpenAI directo, no `LLMWrapper` | Anthropic no tiene embeddings, asi que el fallback no aplica, y la cache de completions tampoco. |
| 1536 dims, sin recortar | Matryoshka (`dimensions=`) se discute en el directo. |
| Coseno a mano, sin numpy | Son 3 lineas con `math`; no compensa una dependencia pesada. |

### Endpoint

```
POST /embeddings/ingest
  Input  (IngestRequest):  {"budgets": [ <Budget>, ... ]}
  Output (IngestResponse): {"chunks": [ <EmbeddedChunk>, ... ],
                            "stats": {"total_budgets", "total_chunks", "total_tokens", "estimated_cost_usd"}}
  200 OK · 422 validacion Pydantic · 500 fallo de la API de embeddings o sin OPENAI_API_KEY
            (mensaje generico al cliente, detalle en el log embeddings_ingest_failed)
```

Necesita `OPENAI_API_KEY` en `.env` aunque el LLM de estimacion use Anthropic. Aparece en
Swagger (`http://localhost:8000/docs`) y se puede probar desde ahi. Desde la terminal
(`data/budgets_sample.json` es un array; el endpoint espera `{"budgets": [...]}`):

```bash
cd estimator
docker compose build estimator && docker compose up -d   # reconstruir: tiktoken es nueva

# curl
curl -s -X POST http://localhost:8000/embeddings/ingest \
  -H 'Content-Type: application/json' \
  -d "{\"budgets\": $(cat data/budgets_sample.json)}" | python -m json.tool | tail -8

# httpie (envuelve el array en el campo "budgets")
http POST :8000/embeddings/ingest budgets:=@data/budgets_sample.json
```

Con el sample: 15 presupuestos → 52 chunks → 4126 tokens → 0.0000825 USD, en una sola
llamada (~2 s).

### `compare.py`: dentro y fuera del contenedor

```bash
# Dentro del contenedor (scripts/ y data/ van en la imagen y estan bind-montados):
docker compose exec estimator python scripts/compare.py \
  --text-a "OAuth 2.0 authentication backend for fintech" \
  --text-b "JWT-based authorization service for banking app"

# Fuera del contenedor (desde estimator/, con el .env presente):
uv run python scripts/compare.py \
  --text-a "OAuth 2.0 authentication backend for fintech" \
  --text-b "JWT-based authorization service for banking app"
```

Salida: `Text A`, `Text B`, `Model` y `Cosine similarity: 0.xxxx`. Resultados de las 3
parejas: A (cercanos) 0.5957, B (no relacionados) 0.1920, C (genericos) 0.5407. El analisis
esta en [`app/embedding_pipeline/SANITY_CHECK.md`](app/embedding_pipeline/SANITY_CHECK.md).

Los extras se lanzan igual: `scripts/preview_chunks.py [--show N]` (coste 0) y
`scripts/header_effect.py` (~800 tokens).

### Tests

```bash
uv run pytest tests/embedding_pipeline -v
```

Cubren el chunker (52 chunks, `chunk_id`, cabecera, metadata, tokens), el embedder con un
cliente falso (lotes 100+100+50, orden de los vectores, backoff 1/2/4 y no reintentar un
401), el endpoint (200, 422, 500 sin detalle interno) y la coseno. No gastan tokens.

### Fuera de scope (se ve en el directo)

Otras estrategias de chunking (recursive, semantic, hierarchical, late, contextual
retrieval), comparar modelos de embeddings, enriquecer chunks con un LLM, persistencia
vectorial, busqueda semantica y metricas de retrieval (recall@k, NDCG). La interfaz de
Streamlit no cambia.

## Sesion 6 — Stress test del CAG: medir donde rompe

Hasta la sesion 5 el CAG mete todo en el contexto en cada turno: system prompt con
la `ProjectMetadata` + ventana deslizante (`MAX_TURNS=6`) + transcript + texto
extraido de los adjuntos. Este ejercicio **mide** (no optimiza) en que punto eso
empieza a degradarse, como baseline para comparar con RAG en el modulo 3.

### Que se anadio

| Pieza | Archivo | Para que |
|---|---|---|
| `TurnObservation` + evento `turn_observed` | `app/schemas/session.py`, `app/routers/sessions.py` | Un unico evento por turno con los 13 campos del enunciado (+ coste/latencia del extractor). Tambien viaja en la respuesta (`observation`) y en `GET /sessions/{id}` (`last_observation`). |
| Telemetria del extractor | `app/services/metadata_extractor.py` (`stats=`) | La segunda llamada LLM del turno tambien cuesta: `turn_cost_usd` = estimacion + extractor. |
| Escenarios | `evals/stress/scenarios.py` | `growing`, `pivot` (React Native → Flutter en el turno 5) y `contradiction` (30.000 → 80.000 EUR en el turno 8), 20 turnos cada uno, con un hecho por turno (fact-tracker). |
| PDFs calibrados | `evals/stress/fixtures/build_pdfs.py` | 5/20/50/100 KB de texto extraido, deterministas, con un marcador al principio y otro al final para medir el truncado (`MAX_ATTACHMENT_CHARS=20.000`). Los PDF no se comitean. |
| Metricas | `evals/stress/metrics.py` | `LatencyBudgetMetric`, `CostBudgetMetric`, `MemoryDriftMetric` (match exacto case-insensitive, sin LLM-as-judge). |
| Runner | `evals/stress/run.py` | escenarios × tamanos × repeticiones → `evals/stress/results.csv` (una fila por turno). |
| Analisis | `evals/stress/analyze.py` | CSV → tablas Markdown del reporte (solo stdlib). |
| Reporte | `evals/stress/REPORT.md` | El entregable: tabla resumen, tres curvas en tabla y la lectura. |

### Como reproducirlo

```bash
cd estimator
docker compose up -d                       # API en :8000 (un solo worker)
uv run python -m evals.stress.fixtures.build_pdfs
uv run python -m evals.stress.run --http http://localhost:8000 \
    --scenarios growing,pivot,contradiction --attachment-sizes 0,5,20,50,100 \
    --repeats 3 --concurrency 6 --output evals/stress/results.csv
uv run python -m evals.stress.analyze evals/stress/results.csv
uv run pytest tests/test_stress_metrics.py tests/test_stress_runner.py -v
```

Dos decisiones del runner que afectan a los numeros: el turno 1 lleva una
referencia unica por sesion (*cache-bust*; si no, las repeticiones serian aciertos
de la cache exacta) y el adjunto se envia solo en el turno 1 (`--attach-every-turn`
para lo contrario).

## Sesion 5 — Memoria conversacional y contexto enriquecido

![Conversacion de 3 turnos con la memoria del proyecto](assets/session5-conversation.png)

El estimador deja de ser transaccional: el cliente refina **el mismo proyecto** turno a
turno, adjunta documentos y el servicio recuerda de que proyecto se habla.

### Historial vs memoria

Son dos estructuras separadas en `app/services/sessions.py`, dentro de una `Session`
indexada por `session_id`:

- **Historial** (`ConversationHistory`): los mensajes user/assistant literales, lo que
  viaja en el array `messages`. Usa una **ventana deslizante** de `MAX_TURNS=6` turnos
  (un turno = par user+assistant, configurable en `.env`). El turno en curso cuenta:
  cada llamada lleva como mucho los 5 turnos anteriores + el mensaje nuevo. El system
  prompt no se guarda: `to_messages_list()` lo regenera en cada turno con la memoria
  actual y siempre va primero.
- **Memoria** (`ProjectMetadata`): los hechos del proyecto (`project_name`,
  `assumed_team_size`, `mentioned_technologies`, `agreed_scope`). Se inyecta en el
  system prompt (`v3`) dentro de `<project_metadata>`, que esta vacio en el primer
  turno. Aunque la ventana descarte el turno donde se dijo el nombre, el nombre sigue.

Las sesiones viven en un **diccionario en memoria del proceso** (`SessionStore`), sin BD
ni Redis. Es volatil a proposito en esta fase: un reinicio (o un `--reload` al editar
codigo) borra las conversaciones (el cliente recibe 404 y ofrece empezar otra), y el
servicio debe correr con **un solo worker**, porque cada proceso tendria su propio
diccionario. Un `Lock` por sesion evita que dos peticiones simultaneas se pisen.

### Adjuntos: camino B (extraccion local)

`app/services/attachments.py` extrae el texto con **pypdf** (PDF) y **python-docx**
(Word, parrafos y tablas) y lo anade al mensaje de usuario con separadores
`--- attachment: nombre.pdf ---`. Elegimos el camino B porque:

- **Mantiene el fallback:** un archivo subido a la Files API de OpenAI no existe para
  Anthropic, asi que el camino A romperia el fallback del Router.
- **Mantiene la cache exact-match:** el texto del documento forma parte del prompt y,
  por tanto, de la clave.
- **Prepara el chunking de RAG del modulo 3.**

Limites:
- Solo `.pdf` y `.docx`; otro tipo devuelve **415**.
- Un archivo corrupto, de mas de 5 MB o sin texto (un PDF escaneado necesitaria OCR)
  devuelve **422**. El selector de Streamlit usa las mismas constantes (tipos y
  `max_upload_size=5`), asi que un archivo demasiado grande se rechaza en el navegador
  antes de subirse.
- El texto se recorta a 20 000 caracteres por archivo, porque se queda en el historial
  de los turnos siguientes.

### Como se extrae el project_metadata: LLM extractor

Tras cada respuesta, `app/services/metadata_extractor.py` hace una **segunda llamada**
al LLM con su propio prompt (`prompts/extraction/v1/`): recibe la memoria actual y el
ultimo turno completo (con adjuntos) y devuelve solo un JSON. Ese JSON se valida con
Pydantic y se **fusiona** con la memoria anterior:
- los campos que vienen `null` no borran lo que ya habia;
- las tecnologias se acumulan sin duplicados.

Lo elegimos frente a la heuristica con regex porque sobre una estimacion en texto
libre una regex no saca de forma fiable el tamano del equipo ni el alcance acordado.
El coste es una llamada corta mas por turno (`max_tokens=400`, mismo modelo barato y
misma cache). Si el extractor falla (JSON roto o proveedor caido), la estimacion se
devuelve igual y la memoria se queda como estaba.

### Endpoints

| Metodo | Ruta | Uso |
|---|---|---|
| `POST` | `/api/v1/sessions` | Crea una sesion vacia: `{"session_id": "<uuid4>", "max_turns": 6}` |
| `POST` | `/api/v1/sessions/{session_id}/estimate` | `multipart/form-data`: `transcript`, `attachments[]` opcionales y los parametros tipados (`project_type`, `detail_level`, `output_format`, con valores por defecto). Devuelve el `EstimationResponse` de la sesion 4 + `project_metadata`, `turn`, `turns_in_window` y `attachments` |
| `GET` | `/api/v1/sessions/{session_id}` | Memoria e historial guardado de la sesion (depuracion) |

El historial y la memoria solo cambian si la llamada al LLM tiene exito: un 502 deja la
sesion como estaba.

```bash
SID=$(curl -s -X POST localhost:8000/api/v1/sessions | jq -r .session_id)
curl -s -X POST localhost:8000/api/v1/sessions/$SID/estimate \
  -F "transcript=Proyecto llamado VetCare: citas online para 12 clinicas veterinarias." \
  -F project_type=web_saas -F output_format=line_items | jq '{turn, project_metadata}'
curl -s -X POST localhost:8000/api/v1/sessions/$SID/estimate \
  -F "transcript=Te adjunto la especificacion; ajusta la estimacion." \
  -F "attachments=@spec.pdf;type=application/pdf" | jq '{turn, project_metadata, attachments}'
```

### Cliente Streamlit

`streamlit_app.py` usa `st.navigation` con dos paginas:

- **Conversation** (`ui/conversation.py`, la de inicio):
  - Crea la sesion al cargar la pagina y guarda el `session_id` en `st.session_state`.
  - Muestra los turnos con `st.chat_message` y tiene un campo de texto con un selector
    multiple de PDF/Word.
  - En el sidebar estan:
    - la **memoria** del proyecto (`project_metadata`);
    - el indicador de la **ventana** (por ejemplo "3 / 6 turns kept");
    - las metricas de la ultima llamada;
    - el boton **New conversation**, que crea otra sesion y resetea la pagina.
- **Quick estimate** (`ui/quick_estimate.py`): el formulario de la sesion 4, sin cambios.

### Tests de la sesion 5

- **`tests/test_session_endpoints.py`**: tests de integracion con `httpx.AsyncClient` y
  `ASGITransport`. El LLM se sustituye por un stub que registra cada `messages`.
  Cubren lo que pide el ejercicio:
  - dos turnos actualizan el `project_metadata`: el nombre se conserva y las
    tecnologias se acumulan;
  - un PDF adjunto llega al prompt y cambia un campo concreto de la salida;
  - con 8 turnos el historial enviado nunca pasa de `MAX_TURNS`.

  Tambien cubren `.docx`, 404, 415, transcript vacio y un 502 que no toca la sesion.
- **Tests unitarios:**
  - `test_sessions.py`: ventana y merge de la memoria;
  - `test_attachments.py`: extraccion, limites y errores;
  - `test_metadata_extractor.py`: parseo y tolerancia a fallos;
  - `prompts/test_estimation_v3.py`: bloque vacio o lleno y separadores.
- Los PDF y `.docx` de prueba se generan en memoria (`tests/helpers.py`), sin binarios
  en el repo.

## Sesion 4 — Del chat a la interfaz de producto

![Formulario de la sesion 4](assets/session4-form.png)

El estimador deja de ser un chat. Dos cambios que nacen de la misma decision:

1. **Formulario tipado en vez de textarea libre.** El cliente envia un
   `EstimationRequest` con `description` (20-2000 caracteres), `project_type`,
   `detail_level` y `output_format` como enums. El espacio de tareas es acotado, asi
   que el producto decide como se pregunta al modelo y el usuario solo aporta datos.
   Streamlit reutiliza la misma clase Pydantic que valida el servicio, por lo que un
   formulario invalido se rechaza antes de salir del navegador.
2. **El prompt sale del codigo a templates Jinja2 versionados** en
   `app/prompts/estimation/<version>/`:
   - `system.j2` — rol, reglas, un bloque `{% if %}` por `output_format` y otro por
     `detail_level` (con `detailed` pide listar las asunciones de cada fase), e
     `{% include %}` de los ejemplos.
   - `user.j2` — la descripcion dentro de `<project_description>`.
   - `examples.j2` — tres estimaciones few-shot inventadas. Se definen una vez como
     datos y se pintan en el mismo formato y nivel de detalle pedidos, para que los
     ejemplos nunca contradigan las instrucciones.

`render_estimation_prompt(request, version="v1")` usa `StrictUndefined` (una variable
mal escrita rompe el render en vez de producir un hueco vacio), `trim_blocks` y
`lstrip_blocks`. El endpoint envia `system` y `user` como mensajes separados.

### El formulario (Streamlit)

- **Campos:** descripcion, tipo de proyecto, nivel de detalle, formato de salida y
  version del prompt (la lista sale de `GET /api/v1/prompts/versions`).
- **Stream the answer** (activado por defecto): llama a `POST /api/v1/estimate/stream`
  y pinta el texto con `st.write_stream` mientras el modelo lo genera. Desactivado,
  usa `POST /api/v1/estimate` y muestra la respuesta completa de golpe. Es el mismo
  prompt y la misma cache: solo cambia el transporte. Las metricas del sidebar salen
  del evento `metrics` del stream o del `EstimationResponse`.
- **Sidebar:** modelo que respondio, version del prompt, tokens de entrada y salida,
  tiempo de respuesta, aviso *Served from Redis cache* y los mensajes `system` / `user`
  exactos enviados (via `POST /api/v1/prompt/preview`, sin coste de tokens).
- **Clear result** solo limpia la pantalla (`st.session_state`); **no** borra la cache
  de Redis, que es compartida por todos los clientes. Para forzar una llamada real,
  cambia algun parametro del formulario o borra la cache (ver
  [Verificar la cache](#verificar-la-cache)).

### Notas didacticas en el codigo

El codigo de la sesion lleva comentarios `NOTA:` en espanol que explican que hace cada
pieza y por que (loader Jinja2, templates, schemas, router, SSE, Streamlit, tests,
cache y Router). Para recorrerlas:

```bash
grep -rn "NOTA" app/ ui/ tests/ streamlit_app.py
```

En los `.j2` las notas son comentarios Jinja (`{#  #}`), que **no** llegan al modelo:
el prompt renderizado es identico con y sin ellas.

### Versionado de prompts

- Una version publicada **no se edita**: para cambiar el prompt se crea `v2/` junto a
  `v1/`. Asi cada `prompt_version` registrado apunta siempre al texto exacto que
  produjo una respuesta, y se pueden comparar versiones con el mismo input.
- `v2` cambia **una sola cosa** respecto a `v1`: un tono orientado al cliente no
  tecnico, con resumen ejecutivo al inicio. Mismos ejemplos y mismo mensaje de usuario.
- Se elige con `?prompt_version=v2` (o el selector del formulario). Una version
  inexistente devuelve 422; solo se aceptan directorios que existen en disco.
- La clave de cache incluye el prompt renderizado, asi que cambiar de version o de
  parametro invalida la cache sin hacer nada.
- Cada render emite el log `prompt_rendered` con la version y un hash corto del
  contenido, para saber en produccion que prompt exacto se uso.

### Que cubren los tests de template (y que no)

`tests/prompts/` comprueba el **texto renderizado**: que la descripcion aparece literal
dentro de `<project_description>`, que `phases_table` / `confidence_pct` solo aparecen
con ese formato, que la instruccion de asunciones por fase solo aparece con
`detailed`, que las 36 combinaciones renderizan sin restos de Jinja, que una version
desconocida falla y que `StrictUndefined` rompe ante una variable mal escrita. Corren
en milisegundos y sin red.

**No** dicen nada de la calidad de la respuesta del modelo: que el LLM respete el
formato, acierte las horas o no invente requisitos se evalua aparte (evals y
guardrails, siguientes sesiones).

### Endpoints

| Metodo | Ruta | Uso |
|---|---|---|
| `POST` | `/api/v1/estimate?prompt_version=v1` | Estimacion completa (`EstimationResponse`) |
| `POST` | `/api/v1/estimate/stream?prompt_version=v1` | La misma estimacion por SSE (`token`, `metrics`, `done`) |
| `POST` | `/api/v1/prompt/preview?prompt_version=v1` | `(system, user)` renderizados, sin llamar al LLM |
| `GET` | `/api/v1/prompts/versions` | Versiones disponibles (`["v1", "v2"]`) |

## Sesion 3 — LiteLLM, Redis cache, SSE y Streamlit

A partir de la Sesion 3 el servicio incorpora una capa de wrapper sobre el LLM que anade:

- **Fallback de proveedor** (LiteLLM Router) — si el modelo primario falla, se intenta el secundario
- **Cache exact-match** en Redis — la misma transcripcion no vuelve a pagar tokens
- **Streaming SSE** — endpoint `POST /api/v1/estimate/stream` que emite los tokens segun llegan
- **UI Streamlit** — cliente real del servicio (en la sesion 4 pasa a ser un formulario)

### Fallback real: un grupo por modelo en el Router

El Router de LiteLLM agrupa los despliegues por `model_name`. Si el primario y el
fallback comparten nombre, el Router los trata como **intercambiables** y la estrategia
por defecto (`simple-shuffle`) reparte el trafico entre ambos: en una prueba de 200
llamadas, 87 fueron a Claude aunque OpenAI respondia bien. Eso no es un fallback, es
un balanceo de carga (y Claude Haiku cuesta ~7x mas por token que `gpt-4o-mini`).

Para que el secundario se use **solo cuando el primario falla**, cada modelo vive en su
propio grupo y `fallbacks` enlaza uno con otro (`app/services/llm_wrapper.py`):

```python
PRIMARY_GROUP = "estimator"
FALLBACK_GROUP = "estimator-fallback"

Router(
    model_list=[
        {"model_name": PRIMARY_GROUP, "litellm_params": {"model": primary_model, ...}},
        {"model_name": FALLBACK_GROUP, "litellm_params": {"model": fallback_model, ...}},
    ],
    fallbacks=[{PRIMARY_GROUP: [FALLBACK_GROUP]}],
    num_retries=num_retries,
)

# Todas las llamadas van al grupo primario; LiteLLM salta al fallback si falla
self.router.completion(model=PRIMARY_GROUP, ...)
```

Resultado: el 100% de las llamadas sanas las responde `PRIMARY_MODEL`, y con OpenAI
caido (p. ej. una API key invalida) responde `FALLBACK_MODEL`. El modelo que
realmente respondio aparece en el sidebar de Streamlit y en el log `llm_call_completed`
/ `llm_stream_completed`. El test
`test_router_always_picks_primary_and_falls_back_on_failure` evita que se vuelvan a
juntar en un mismo grupo.

Para que el fallback funcione hace falta `ANTHROPIC_API_KEY` en `.env`; sin ella la
app arranca igual pero no tiene respaldo.

### Arrancar la stack completa

```bash
cd estimator
docker compose up --build
# La API queda en http://localhost:8000, Streamlit en http://localhost:8501
# y Redis en redis://localhost:6379
```

### Probar el endpoint SSE

```bash
curl -N -X POST http://localhost:8000/api/v1/estimate/stream \
  -H 'Content-Type: application/json' \
  -d '{"description": "Small CRM with auth, contacts and roles. MVP in six weeks.",
       "project_type": "web_saas", "detail_level": "summary", "output_format": "line_items"}'
```

### Verificar la cache

```bash
# La misma peticion dos veces — la segunda devuelve cache_hit: true
curl -s localhost:8000/api/v1/estimate -H 'Content-Type: application/json' \
  -d '{"description": "Small CRM with auth, contacts and roles. MVP in six weeks.",
       "project_type": "web_saas", "detail_level": "summary", "output_format": "line_items"}' \
  | jq '{cache_hit, cost_usd}'

# Inspeccionar las claves en Redis
docker compose exec redis redis-cli KEYS 'estimation:*'

# Borrar solo las estimaciones cacheadas (o todo Redis con FLUSHDB)
docker compose exec redis sh -c 'redis-cli --scan --pattern "estimation:*" | xargs -r redis-cli del'
```

### Streamlit

Streamlit levanta con `docker compose up` como el servicio `streamlit` y llama a la API
por HTTP. Abrir [http://localhost:8501](http://localhost:8501).
Dentro de la red de compose apunta a `http://estimator:8000`.

Para correrlo **fuera** de Docker (contra la API en `localhost:8000`):

```bash
cd estimator
uv sync
uv run streamlit run streamlit_app.py
```

La URL del backend se lee de `ESTIMATOR_API_BASE_URL` (default `http://localhost:8000`).

---

> Este proyecto forma parte del **Master en AI Engineering** y servira como base para evolucionar hacia una arquitectura RAG con base de datos vectorial en modulos posteriores.
