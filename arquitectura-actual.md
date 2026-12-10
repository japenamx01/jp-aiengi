# Diagnóstico arquitectónico — Sesión 09 (pre-work)

Estado del servicio IA `estimator` al cierre de la Sesión 08, qué hace hoy cuando le llega una
transcripción cruda (`02_ambiguous.txt`), cinco fallos concretos y una propuesta de evolución
para cerrar el bucle **transcripción → estimación fundamentada en presupuestos históricos**.

> Las observaciones van en español; comandos, payloads y nombres de campo en inglés. Todas las
> cifras de este documento salen de ejecuciones reales (2026-12-09) contra el stack de
> `docker compose` con el corpus de `data/budgets_sample.json` ingerido (15 documentos, 52 chunks,
> todos con embedding).

> **Correspondencia de nombres.** El enunciado habla de `ingest/`, `embedding_pipeline/` y
> `storage/`. En este repo: la ingesta y el embedding viven juntos en
> `app/embedding_pipeline/` (`chunker.py`, `embedder.py`, `ingest.py`, `router.py`) y el
> almacenamiento en `app/embedding_pipeline/store.py` + `app/db/` (modelos SQLAlchemy) +
> `alembic/` (esquema). La conversión de adjuntos a texto de las sesiones está en
> `app/services/attachments.py`.

---

## 1. Diagrama de la arquitectura actual

Leyenda: **verde** = implementado y conectado al flujo de estimación · **azul** = implementado
(S07–S08) pero **aislado**: nadie del flujo de estimación lo llama · **rojo discontinuo** =
el punto donde acaba lo que existe. No hay ninguna flecha que lleve los chunks recuperados hasta
el LLM que estima.

```mermaid
flowchart TB
    subgraph FE["① Frontend — Streamlit (streamlit_app.py)"]
        QE["ui/quick_estimate.py<br/>formulario → EstimationRequest"]
        CV["ui/conversation.py<br/>transcript + adjuntos por turno"]
    end

    subgraph BIZ["② Backend de negocio"]
        NOBIZ["(no existe como capa propia)<br/>Streamlit llama directo a FastAPI;<br/>las reglas de negocio — tarifas 62.50/50 EUR/h —<br/>viven en el prompt system.j2"]
    end

    subgraph AI["③ Servicio IA — estimator (FastAPI)"]
        direction TB

        subgraph GEN["Flujo de estimación (S04–S06) — CAG"]
            R_EST["POST /api/v1/estimate · /estimate/stream<br/>routers/estimations.py"]
            R_SES["POST /api/v1/sessions/{id}/estimate<br/>routers/sessions.py<br/>transcript ≤ 4000 chars"]
            ATT["services/attachments.py<br/>PDF/DOCX → texto"]
            PROMPTS["prompts/estimation/v1..v3 (Jinja2)<br/>3 ejemplos FIJOS en examples.j2<br/>(ascensores, vacaciones, BigQuery)"]
            META["services/metadata_extractor.py<br/>2ª llamada LLM → ProjectMetadata"]
            WRAP["services/llm_wrapper.py<br/>LiteLLM Router: gpt-4o-mini → claude-haiku<br/>cache Redis"]
        end

        subgraph RAGIN["Pipeline de embeddings + búsqueda (S07–S08)"]
            R_ING["POST /embeddings/ingest<br/>{source_path, document_type, content: Budget}"]
            R_SRCH["POST /search<br/>{query ≤ 2000 chars, k ≤ 50}"]
            CHUNK["chunker.py<br/>1 componente = 1 chunk<br/>texto = cabecera proyecto/sector + detalle"]
            EMB["embedder.py<br/>OpenAI text-embedding-3-small (1536)"]
            STORE["store.py<br/>ORDER BY embedding &lt;=&gt; q LIMIT k<br/>(sin umbral, sin filtros, sin índice)"]
        end

        END_RAG(["FIN: lista de k chunks + distancias<br/>→ JSON al cliente HTTP"])
    end

    subgraph DATA["Datos"]
        PG[("PostgreSQL + pgvector<br/>documents 1→N chunks<br/>15 presupuestos / 52 chunks")]
        REDIS[("Redis<br/>cache exacta")]
        SEED["data/budgets_sample.json<br/>(scripts/query_examples.py)"]
    end

    QE -->|"JSON: description + enums"| R_EST
    CV -->|"multipart: transcript + files"| R_SES
    R_SES --> ATT
    R_EST --> PROMPTS
    R_SES --> PROMPTS
    PROMPTS -->|"[system, user]"| WRAP
    R_SES --> META --> WRAP
    WRAP <--> REDIS
    WRAP -->|"texto de la estimación"| CV
    WRAP -->|"texto de la estimación"| QE

    SEED -->|"script, no la UI"| R_ING
    R_ING --> CHUNK --> EMB --> STORE
    R_SRCH -->|"query"| EMB
    R_SRCH --> STORE
    STORE <--> PG
    R_SRCH --> END_RAG

    classDef done fill:#d8f3dc,stroke:#2d6a4f,color:#081c15
    classDef island fill:#dbe9f6,stroke:#1d4e89,color:#03045e
    classDef missing fill:#fff,stroke:#c1121f,stroke-width:2px,stroke-dasharray:6 4,color:#c1121f
    classDef data fill:#f1f1f1,stroke:#666,color:#222
    class QE,CV,R_EST,R_SES,ATT,PROMPTS,META,WRAP done
    class R_ING,R_SRCH,CHUNK,EMB,STORE island
    class END_RAG,NOBIZ missing
    class PG,REDIS,SEED data
```

**Lectura del diagrama.** Hay dos islas. La de la izquierda (verde) sí recibe transcripciones y
devuelve estimaciones, pero las fundamenta en 3 ejemplos inventados y estáticos (CAG). La de la
derecha (azul) conoce los 15 presupuestos reales con sus horas, pero solo sabe devolver chunks
ordenados por distancia a un cliente HTTP: ningún componente de la UI la llama, solo
`scripts/query_examples.py`. **Si hoy llega una transcripción, el flujo se queda corto en dos
sitios**: por la izquierda estima sin mirar los presupuestos; por la derecha, `/search` ni
siquiera la acepta entera (ver paso 2a) y, si la acepta, termina en `END_RAG`.

---

## 2. Trace anotado de `02_ambiguous.txt`

Todo el trace lo hace un único script cliente, `examples/trace_s09.py`, que **no añade nada al
servicio**: usa el módulo de embeddings real del servicio (`app.dependencies.build_embedder()`)
para el paso 1 y `POST /search` por HTTP para el paso 2.

```bash
# Stack levantado y corpus ingerido (idempotente: 409 = ya estaba)
cd estimator
docker compose up -d
docker compose run --rm estimator alembic upgrade head
docker compose run --rm estimator python scripts/query_examples.py

# Trace (lee OPENAI_API_KEY de estimator/.env, igual que el servicio)
uv run python ../examples/trace_s09.py ../examples/transcripts/02_ambiguous.txt
```

Equivalente con `curl` para el paso 2 (mismo payload que envía el script):

```bash
jq -Rs '{query: ., k: 5}' ../examples/transcripts/02_ambiguous.txt \
  | curl -s -X POST http://localhost:8000/search \
         -H 'Content-Type: application/json' -d @- | jq .
```

### Paso 1 — Embeber la transcripción completa

No existe ya un endpoint que devuelva un vector crudo (en S08 `/embeddings/ingest` dejó de
devolver vectores y `/search` embebe la query por dentro), así que el script llama a
`OpenAIEmbedder.embed_one()`, la **misma función** que usa `/search` para la query.

```text
STEP 1 — embedding of the full transcript (service embedder module)
chars           : 2854            (890 tokens con tiktoken cl100k_base)
model           : text-embedding-3-small
dimensionality  : 1536
L2 norm         : 0.999812
first component : 0.006241
last component  : 0.018997
```

> **Comentario.** La norma ≈ 1 confirma que OpenAI devuelve vectores normalizados, así que la
> distancia coseno equivale a `1 − producto escalar`; las componentes sueltas no significan nada
> por sí mismas. Este vector es el "centro de gravedad" de **toda** la reunión: tienda familiar,
> conservas y vino, venta online, fidelización por puntos, panel con gráficas, pago con tarjeta,
> emails de pedido… pero también la sobrina, el primo de Francia, el cuaderno y los saludos. Un
> solo punto en 1536 dimensiones para seis necesidades distintas más el ruido conversacional.
> Ojo con la asimetría: el embedder acepta los 2854 caracteres sin problema; quien los rechaza es
> el contrato HTTP de `/search` (paso 2a).

### Paso 2 — Búsqueda semántica (top-5)

**2a. La transcripción completa, tal cual:**

```text
STEP 2a — POST /search with the FULL transcript, k=5
HTTP 422
{
  "detail": [
    {
      "type": "string_too_long",
      "loc": ["body", "query"],
      "msg": "String should have at most 2000 characters",
      "input": "Reunión exploratoria — sin título claro todavía\nCliente: Rubén Castaño …",
      "ctx": {"max_length": 2000}
    }
  ]
}
```

> **Comentario.** El sistema **no puede** buscar con la transcripción: `SearchRequest.query`
> tiene `max_length=2000` (pensado en S08 para queries cortas tipo "fraud detection in real-time
> payments"). Una reunión de cinco minutos ya ocupa 2854 caracteres; una de una hora, unos 30 000.

**2b. Lo que haría un cliente ingenuo para "pasar la validación": truncar a 2000 caracteres.**
El corte cae en `[00:03:40] … ¿Tenéis volumen previsto,` y se pierde todo lo posterior: mercados
(España, quizá Francia), **los emails de confirmación de pedido** y la petición explícita de
"decidme un número".

```text
STEP 2b — POST /search with transcript[:2000], k=5
search_time_ms=1227  embedding_time_ms=1184  db_time_ms=43  results=5
   #  distance     sim  sector      chunk
   1    0.5973  0.4027  ecommerce   BUD-2024-005::CART-002
   2    0.6053  0.3947  ecommerce   BUD-2024-005::CATALOG-001
   3    0.6316  0.3684  ecommerce   BUD-2024-005::STORE-004
   4    0.6318  0.3682  ecommerce   BUD-2024-005::RECO-003
   5    0.6400  0.3600  ecommerce   BUD-2024-007::INV-003
```

Respuesta cruda (el campo `query` se abrevia; el resto, tal cual):

```json
{
  "query": "Reunión exploratoria — sin título claro todavía\nCliente: Rubén Castaño (gerente, Casa Castaño — tienda de productos gour…(2000 chars)",
  "k": 5,
  "search_time_ms": 1612,
  "embedding_time_ms": 1608,
  "db_time_ms": 5,
  "results": [
    {
      "chunk_id": 17,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
      "distance": 0.5972724414529538,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "chunk_key": "BUD-2024-005::CART-002",
        "complexity": "high",
        "token_count": 78,
        "component_id": "CART-002",
        "technologies": [
          "node",
          "redis",
          "postgresql"
        ],
        "client_sector": "ecommerce",
        "estimated_hours": 140,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 16,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.6053181799294569,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "chunk_key": "BUD-2024-005::CATALOG-001",
        "complexity": "medium",
        "token_count": 76,
        "component_id": "CATALOG-001",
        "technologies": [
          "node",
          "graphql",
          "elasticsearch"
        ],
        "client_sector": "ecommerce",
        "estimated_hours": 150,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 19,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
      "distance": 0.6316342681587463,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "chunk_key": "BUD-2024-005::STORE-004",
        "complexity": "low",
        "token_count": 72,
        "component_id": "STORE-004",
        "technologies": [
          "next_js",
          "react"
        ],
        "client_sector": "ecommerce",
        "estimated_hours": 60,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 18,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
      "distance": 0.631790668064339,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "chunk_key": "BUD-2024-005::RECO-003",
        "complexity": "medium",
        "token_count": 78,
        "component_id": "RECO-003",
        "technologies": [
          "node",
          "redis"
        ],
        "client_sector": "ecommerce",
        "estimated_hours": 110,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 26,
      "document_id": 7,
      "chunk_type": "budget_component",
      "content": "[Project: Grocery delivery app with slot booking and route optimization]\n[Client sector: ecommerce | Year: 2024 | Main tech: go]\n\nComponent: Real-time inventory sync\nDescription: Near-real-time inventory synchronization from store systems with out-of-stock substitution suggestions.\nTech stack: go, kafka\nComplexity: medium\nEstimated hours: 120",
      "distance": 0.6399211188259206,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-007",
        "chunk_key": "BUD-2024-007::INV-003",
        "complexity": "medium",
        "token_count": 71,
        "component_id": "INV-003",
        "technologies": [
          "go",
          "kafka"
        ],
        "client_sector": "ecommerce",
        "estimated_hours": 120,
        "main_technology": "go"
      }
    }
  ]
}
```

**2c. ¿Discrimina el ranking? Misma query, k=50 (52 chunks en total):**

```text
top1=0.5973  top5=0.6399  last=0.7718
range top1..last = 0.1746
  ecommerce   n=14  best=0.5973  mean=0.6606
  finance     n=14  best=0.6612  mean=0.7212
  healthcare  n=12  best=0.6750  mean=0.7336
  industrial  n=10  best=0.6718  mean=0.7082
  watched BUD-2024-003::DASH-004     rank=8  distance=0.6612    (Merchant dashboard)
  watched BUD-2024-014::KPI-004      rank=13  distance=0.6850   (Operations KPI reporting)
  watched BUD-2024-010::CARE-003     rank=39  distance=0.7359   (Care team dashboard)
  watched BUD-2024-001::NOTIF-004    rank=None  distance=-      (Push and email notifications)
```

> **Comentario.** El mejor chunk del corpus tiene similitud 0.40; el peor, 0.23. Todo el corpus
> cabe en una franja de 0.17 de distancia y la mejor puntuación ni siquiera es "alta" en términos
> absolutos. El sector sí separa: ecommerce gana en media. Pero los componentes que resuelven
> peticiones concretas del cliente viven en presupuestos de otros sectores y se quedan fuera: el
> panel (DASH-004) en el puesto 8, el informe de KPIs en el 13, y **el de emails (NOTIF-004) no
> aparece ni en el top-50: es uno de los dos chunks más lejanos de los 52**.

**2d / 2e. Controles: ¿es culpa de la query o del sistema?** Escribo a mano una query limpia con
las seis peticiones del cliente, primero en español y luego en inglés (el idioma del corpus).
No es un reformulador: es un experimento manual para aislar variables.

```text
STEP 2d — control: short hand-written query, k=5
query: Tienda online de productos gourmet (conservas, vino, aceite) con catálogo, carrito y pago
       con tarjeta, programa de fidelización por puntos, panel de control de pedidos, ventas y
       stock, y emails de confirmación de pedido.
   #  distance     sim  sector      chunk
   1    0.6037  0.3963  ecommerce   BUD-2024-005::CART-002
   2    0.6170  0.3830  ecommerce   BUD-2024-005::CATALOG-001
   3    0.6410  0.3590  ecommerce   BUD-2024-007::INV-003
   4    0.6571  0.3429  ecommerce   BUD-2024-005::RECO-003
   5    0.6595  0.3405  ecommerce   BUD-2024-005::STORE-004

STEP 2e — control: the same hand-written query in English, k=5
query: Online store for gourmet food products (canned goods, wine, olive oil) with catalog, cart
       and card payment, loyalty points program, dashboard of orders, sales and stock, and order
       confirmation emails.
   #  distance     sim  sector      chunk
   1    0.4791  0.5209  ecommerce   BUD-2024-005::CART-002
   2    0.5065  0.4935  ecommerce   BUD-2024-005::CATALOG-001
   3    0.5452  0.4548  ecommerce   BUD-2024-007::INV-003
   4    0.5595  0.4405  ecommerce   BUD-2024-005::RECO-003
   5    0.5624  0.4376  ecommerce   BUD-2024-005::STORE-004
```

> **Comentario.** Dos conclusiones. (1) Limpiar la query **no cambia el ranking**: son los mismos
> 5 chunks que con la transcripción truncada; el panel y los emails siguen fuera aunque ahora
> están escritos explícitamente. El problema no es la redacción, es meter seis necesidades en un
> único vector. (2) Pasar la query al inglés baja todas las distancias ~0.12 (0.60 → 0.48) sin
> alterar el orden: el cruce de idiomas ES → EN cuesta similitud absoluta, lo que hace inútil
> cualquier umbral fijo que no tenga en cuenta el idioma.

### Paso 3 — Lectura de los chunks devueltos (2b)

| # | Chunk | Presupuesto histórico | Sector | ¿Relevante para Rubén? |
|---|-------|-----------------------|--------|------------------------|
| 1 | `BUD-2024-005::CART-002` — Cart and checkout service (140 h, high) | Headless e-commerce storefront with personalized recommendations (node) | ecommerce | **Sí.** Carrito + checkout + integración de pasarela de pago: es justo el "que no se me vayan en el último paso". Aunque sobredimensionado (motor de promociones, impuestos) para una tienda pequeña. |
| 2 | `BUD-2024-005::CATALOG-001` — Product catalog API (150 h, medium) | El mismo BUD-2024-005 | ecommerce | **Parcial.** Necesita catálogo, pero no GraphQL + Elasticsearch + multidivisa para unas decenas de conservas y vinos. Sirve como cota alta, no como referencia de horas. |
| 3 | `BUD-2024-005::STORE-004` — Storefront PWA (60 h, low) | El mismo BUD-2024-005 | ecommerce | **Sí.** La tienda visible ("que la gente entre, vea los productos y compre"). Es la referencia más proporcionada al caso. |
| 4 | `BUD-2024-005::RECO-003` — Personalized recommendations (110 h, medium) | El mismo BUD-2024-005 | ecommerce | **No.** El cliente nunca pide recomendaciones; pidió **fidelización por puntos**. Entra por cercanía temática ("cliente que repite"), y es un falso positivo que inflaría el presupuesto en 110 h. |
| 5 | `BUD-2024-007::INV-003` — Real-time inventory sync (120 h, medium) | Grocery delivery app with slot booking and route optimization (go) | ecommerce | **Dudoso.** Rubén quiere *ver* el stock en un panel, no sincronizar inventario de tiendas en tiempo real con Kafka. Comparte la palabra "stock" y el carácter de alimentación, no la necesidad. |

**Balance honesto.** El resultado no es malo para la mitad "tienda online": 2 chunks claramente
útiles y 1 parcial. Pero es **monotemático**: 4 de 5 vienen del mismo presupuesto, y de las seis
necesidades del cliente cubre solo dos (catálogo/tienda y pago). No hay nada de panel de control,
de emails ni de fidelización; y lo que llega de "más" (recomendaciones, sync de inventario en
tiempo real) empujaría la estimación hacia arriba con componentes que nadie ha pedido.

---

## 3. Diagnóstico: cinco fallos identificados

### Fallo 1 — La transcripción no cabe en la puerta de entrada de la búsqueda
- **Problema observado:** `POST /search` con la transcripción completa devuelve `422
  string_too_long` (2854 > 2000 caracteres, paso 2a). Si se trunca para que pase, se pierden la
  petición de emails de pedido, los mercados y el "decidme un número" (paso 2b).
- **Causa probable:** `/search` se diseñó en S08 como búsqueda de *queries cortas* escritas por una
  persona; no existe ninguna etapa entre "transcripción cruda" y "query de búsqueda". El límite
  es correcto para lo que era; el error es que no hay nada que convierta lo uno en lo otro.
- **Propuesta de solución:** una etapa previa de **comprensión de la transcripción** que destile
  la reunión (de cualquier longitud) a una lista estructurada de requisitos y restricciones, y que
  sea eso —no el texto bruto— lo que llega al retrieval.

### Fallo 2 — Un único vector para una reunión con seis necesidades: el ranking se queda con la dominante
- **Problema observado:** el top-5 contiene 4 chunks del mismo presupuesto (BUD-2024-005) y solo
  cubre tienda + pago. El panel (DASH-004) queda en el puesto 8 y los emails (NOTIF-004) fuera del
  top-50. Con la query limpia escrita a mano (2d) **el top-5 es idéntico**: el problema no es la
  redacción.
- **Causa probable:** se embebe la reunión entera como un solo punto; el "centro de gravedad" es
  "tienda online de alimentación" y arrastra todo el ranking hacia el presupuesto de e-commerce
  más parecido. Un top-k global no garantiza que cada requisito tenga su representante, ni
  diversidad de presupuestos.
- **Propuesta de solución:** **descomponer** en sub-consultas (una por requisito: catálogo, pago,
  fidelización, panel, emails…), recuperar por separado y **fusionar** con deduplicación y un tope
  de chunks por presupuesto.

### Fallo 3 — La cabecera de proyecto/sector embebida penaliza componentes reutilizables de otros sectores
- **Problema observado:** "Push and email notifications" (BUD-2024-001::NOTIF-004) es
  funcionalmente lo que pide Rubén ("mandar un correo cuando alguien compra") y sin embargo es uno
  de los dos chunks **más lejanos** de los 52 (paso 2c). Igual con los paneles: DASH-004 (rank 8),
  CARE-003 (rank 39). Por sectores, ecommerce tiene media 0.66 y finance 0.72.
- **Causa probable:** decisión de S07 en `chunker.py`: el texto embebido empieza con
  `[Project: Mobile banking API …] [Client sector: finance …]`. Esa cabecera ayuda a desambiguar
  dentro de un proyecto, pero hace que el vector de un componente genérico (emails, paneles,
  autenticación) "huela" al sector de su proyecto de origen y se aleje de clientes de otro sector.
- **Propuesta de solución:** separar *qué es el componente* de *de qué proyecto viene*: indexar
  también una representación del componente sin cabecera (o con cabecera neutra) y usar
  sector/año como **filtro o señal de reordenación** a partir de la metadata, no como parte del
  significado embebido.

### Fallo 4 — No hay noción de "no encontrado": siempre devuelve k chunks, cubran o no la necesidad
- **Problema observado:** la fidelización por puntos no existe en ningún presupuesto del corpus, y
  aun así el sistema devuelve 5 resultados con aspecto de válidos; el más cercano a esa idea es
  RECO-003 (recomendaciones), un falso positivo de 110 h. Las similitudes son todas bajas y
  apiñadas (0.23–0.40, franja de 0.17) y además se desplazan ~0.12 según el idioma de la query
  (2d vs 2e), así que nada en la respuesta distingue "buena referencia" de "lo menos malo".
- **Causa probable:** `store.py` hace `ORDER BY distance LIMIT k` sin umbral ni calibración; y la
  query está en español mientras el corpus está en inglés, lo que comprime todas las
  similitudes por igual.
- **Propuesta de solución:** un **umbral de relevancia calibrado** (con la query normalizada al
  idioma del corpus) y un **informe de cobertura por requisito** que marque explícitamente "sin
  referencia histórica" para que la generación estime ese bloque como incierto en vez de copiar
  horas de un componente que no corresponde.

### Fallo 5 — Lo recuperado nunca llega a la generación: la estimación sigue siendo CAG con ejemplos inventados
- **Problema observado:** `/search` devuelve chunks con `estimated_hours`, `complexity` y
  `budget_id` (p. ej. CART-002, 140 h), pero ese JSON termina en el cliente HTTP (`END_RAG` en el
  diagrama). La ruta que sí estima una transcripción, `POST /api/v1/sessions/{id}/estimate`,
  renderiza `estimation/v3` con 3 ejemplos fijos (app de inspección de ascensores, herramienta de
  vacaciones, pipeline de BigQuery) que no tienen nada que ver con una tienda gourmet.
- **Causa probable:** la Sesión 08 construyó el almacén y la búsqueda como servicio independiente;
  no hay pieza de *augmentation* que meta los chunks en el prompt ni una versión de prompt
  preparada para recibir referencias variables con su procedencia.
- **Propuesta de solución:** un **ensamblador de contexto** que convierta los chunks recuperados
  (por requisito, con horas, complejidad e id de presupuesto) en un bloque de referencias para una
  nueva versión de prompt (`v4`), y una generación que **cite** qué presupuesto respalda cada fase
  y qué fases van sin respaldo.

### Otros

- **Ruido conversacional en el vector:** saludos, marcas de tiempo `[00:03:47]`, la sobrina, el
  primo de Francia y "mi mujer dice que parezco del siglo pasado" se embeben con el mismo peso que
  "pago con tarjeta". Lo resuelve la misma etapa del fallo 1.
- **PII hacia un tercero:** el nombre del cliente ("Rubén Castaño", "Casa Castaño") viaja en
  claro a la API de embeddings de OpenAI en cada búsqueda. El pipeline de PII visto en S06 no
  está aplicado en esta ruta.
- **Latencia dominada por el embedding de la query:** `embedding_time_ms=1184` frente a
  `db_time_ms=43` (2b). El índice HNSW que llega en el directo solo acelerará la parte pequeña.
  Con varias sub-consultas (fallo 2) esto se multiplica si no se embeben en un único batch.
- **`/search` no expone filtros:** la metadata (`client_sector`, `year`, `technologies`) está en
  JSONB con índice GIN, pero el contrato solo acepta `query` y `k`; no se puede pedir "solo
  ecommerce" o "excluye 2023".
- **Corpus pequeño y sin el caso:** 15 presupuestos, ninguno de tienda pequeña/alimentación
  gourmet ni de fidelización. Ningún retriever arregla una referencia que no existe; por eso el
  fallo 4 (saber decir "no tengo") importa tanto.
- **Ruta de estimación con límites distintos:** `/sessions/{id}/estimate` acepta transcripciones de
  hasta 4000 caracteres y `/search` hasta 2000; una transcripción de una hora no cabe en ninguna.

---

## 4. Propuesta de evolución arquitectónica

Leyenda: **naranja con borde grueso** = módulo **NUEVO** · verde = existente que se reutiliza ·
gris claro = existente que pasa a segundo plano. El cambio clave es que ahora **sí hay una
flecha continua** de la transcripción a la estimación, pasando por los presupuestos históricos.

```mermaid
flowchart TB
    subgraph FE["① Frontend — Streamlit"]
        CV["ui/conversation.py<br/>transcript + adjuntos"]
        REVIEW["NUEVO · vista de requisitos<br/>y cobertura (editable)"]
    end

    subgraph BIZ["② Backend de negocio"]
        RULES["NUEVO · reglas de negocio fuera del prompt<br/>tarifas, márgenes, redondeos<br/>aplicadas sobre las horas"]
    end

    subgraph AI["③ Servicio IA — estimator (FastAPI)"]
        direction TB
        R_SES["POST /sessions/{id}/estimate<br/>(existente; su tope de 4000 chars<br/>habrá que revisarlo)"]

        subgraph UNDERSTAND["Comprensión de la transcripción"]
            PII["NUEVO · pseudonimizador PII<br/>(reutiliza lo de S06)"]
            REQX["NUEVO · extractor de requisitos<br/>transcripción → RequirementSet<br/>(funcionales, restricciones, dudas, sector)"]
        end

        subgraph RETRIEVE["Recuperación por requisito"]
            PLAN["NUEVO · planificador de consultas<br/>1 requisito → 1 sub-query en EN"]
            RETR["NUEVO · retriever<br/>batch de embeddings, filtros por metadata,<br/>umbral calibrado, tope por presupuesto"]
            EMB["embedder.py (existente)"]
            STORE["store.py (existente)"]
            COV["NUEVO · informe de cobertura<br/>requisito → refs | 'sin referencia'"]
        end

        subgraph AUGMENT["Aumentación y generación"]
            CTX["NUEVO · ensamblador de contexto<br/>refs con horas, complejidad y budget_id"]
            PV4["NUEVO · prompts/estimation/v4<br/>sin ejemplos fijos; referencias variables"]
            WRAP["llm_wrapper.py (existente)"]
            CITE["NUEVO · validador de salida<br/>cada fase cita budget_id o 'estimación sin respaldo'"]
        end

        R_SRCH["POST /search (existente)<br/>queda como herramienta de inspección"]
        CHUNK["chunker.py (existente)<br/>+ representación sin cabecera de sector"]
    end

    subgraph DATA["Datos"]
        PG[("PostgreSQL + pgvector")]
        REDIS[("Redis")]
    end

    CV -->|"transcript"| R_SES
    R_SES --> PII -->|"texto sin PII"| REQX
    REQX -->|"RequirementSet"| PLAN
    REQX -.->|"requisitos para revisar"| REVIEW
    PLAN -->|"N sub-queries"| RETR
    RETR --> EMB
    RETR -->|"WHERE metadata + ORDER BY &lt;=&gt;"| STORE
    STORE <--> PG
    CHUNK --> PG
    RETR -->|"chunks por requisito + distancias"| COV
    COV -->|"cobertura"| CTX
    COV -.-> REVIEW
    CTX -->|"bloque de referencias"| PV4 --> WRAP
    WRAP <--> REDIS
    WRAP -->|"fases + horas + citas"| CITE
    CITE -->|"estimación en horas"| RULES
    RULES -->|"estimación en EUR, con procedencia"| CV
    R_SRCH --> STORE

    classDef new fill:#ffe5d0,stroke:#e85d04,stroke-width:3px,color:#3d1500
    classDef kept fill:#d8f3dc,stroke:#2d6a4f,color:#081c15
    classDef minor fill:#f4f4f4,stroke:#999,color:#555
    classDef data fill:#f1f1f1,stroke:#666,color:#222
    class REVIEW,RULES,PII,REQX,PLAN,RETR,COV,CTX,PV4,CITE new
    class CV,R_SES,EMB,STORE,WRAP,CHUNK kept
    class R_SRCH minor
    class PG,REDIS data
```

**Qué cambia respecto a la sección 1.** Desaparece `END_RAG`: la salida de la búsqueda ya no
termina en un cliente HTTP, alimenta la generación. Los ejemplos fijos de `v3` se sustituyen por
referencias variables. Y la capa de negocio deja de ser un hueco.

**Responsabilidades, datos y prioridad.** El *pseudonimizador* y el *extractor de requisitos*
convierten la reunión (de cualquier longitud) en un `RequirementSet` sin PII: requisitos
funcionales, restricciones y dudas abiertas (ataca los fallos 1 y "ruido"). El *planificador*
genera una sub-query en inglés por requisito; el *retriever* las embebe en un batch, filtra por
metadata, aplica el umbral y limita chunks por presupuesto (fallos 2 y 3). El *informe de
cobertura* emite `requisito → [chunks con horas] | sin referencia` (fallo 4). El *ensamblador* lo
convierte en el bloque de referencias de `v4`, y el *validador* exige que cada fase cite su
`budget_id` o se declare sin respaldo (fallo 5). Las *reglas de negocio* pasan horas a euros fuera
del LLM. **Si solo pudiera construir una pieza, sería el extractor de requisitos**: los
controles 2d/2e muestran que una query limpia no basta mientras siga siendo un único vector, pero
sin una lista explícita de requisitos no hay nada que descomponer, ni cobertura que medir, ni
fases que citar. Es la condición previa de todos los demás arreglos.
