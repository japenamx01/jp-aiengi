# Sesión 10 — Técnicas avanzadas de recuperación (búsqueda híbrida + reranking)

Documento de trabajo del ejercicio. Las notas didácticas van aquí, en español; el
código, sus comentarios y los logs van en inglés (requisito del enunciado).

**El problema.** "Similar" no es "relevante": la búsqueda vectorial encuentra bien
los candidatos, pero los ordena mal. Un presupuesto de pagos puede quedar por encima
de uno de e-commerce porque los dos comparten vocabulario. Vamos a añadir dos
técnicas y, sobre todo, a **medir** si compensan:

| Config | Búsqueda  | Reranking |
|--------|-----------|-----------|
| A      | Vectorial | No        |
| B      | Híbrida   | No        |
| C      | Vectorial | Sí        |
| D      | Híbrida   | Sí        |

---

## Paso 0 — Entorno y verificación

```bash
cd estimator
docker compose up -d --build
docker compose exec estimator python -m app.generation.rag.retrieval.verify_reranker
uv run python scripts/query_examples.py      # ingiere los 17 presupuestos (idempotente)
```

Diferencias con el enunciado: el servicio se llama `estimator` (no `ai-service`) y la
rama del curso es `session_10`.

**El reranker.** Es un modelo multilingüe (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`)
que tarda ~15–20 s en cargarse la primera vez. La verificación puntúa el documento
relevante con **2,95** y el irrelevante con **−9,01**. Los valores son *logits*, no
probabilidades: lo único que importa es el orden.

### PyTorch solo CPU (imagen de 28 GB → 4,65 GB)

`sentence-transformers` trae `torch` como dependencia. En Linux, la rueda por defecto
de PyPI incluye CUDA (unos 20 GB de paquetes `nvidia-*`), aunque aquí no haya GPU. Lo
arreglamos en tres pasos:

1. **`torch` y `torchvision` del índice CPU de PyTorch** (`[tool.uv.sources]` en
   `pyproject.toml`). Se declaran como dependencias directas solo para poder fijar
   de dónde se descargan. Con `explicit = true` el resto de paquetes sigue viniendo
   de PyPI.
2. **`torchvision` tiene que venir del mismo índice que `torch`.** Si `torchvision`
   viene de PyPI (está compilado contra el torch con CUDA) y `torch` del índice CPU,
   el import falla con `operator torchvision::nms does not exist`. Ese error se
   propaga hasta `transformers` como
   `Could not import module 'PreTrainedModel'`, un mensaje muy engañoso.
3. **`COPY --chown` en lugar de `RUN chown -R`** en el `Dockerfile`. Cada `RUN`
   crea una capa nueva: `chown -R` reescribía los 3,5 GB del venv y los
   **duplicaba** dentro de la imagen. Esta ineficiencia ya existía antes, pero con
   torch dentro se notaba mucho.

---

## Paso 1 — Columna full-text en PostgreSQL

Migración `alembic/versions/0003_session10_fts.py`:

```sql
ALTER TABLE chunks ADD COLUMN content_tsv tsvector
  GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;
CREATE INDEX ix_chunks_content_tsv ON chunks USING gin (content_tsv);
```

**Por qué una columna generada (`GENERATED ... STORED`).** PostgreSQL recalcula el
`tsvector` en cada INSERT/UPDATE de `content`. No hace falta trigger ni código en la
ingesta que pueda olvidarse de rellenarla, y las filas existentes se rellenan con el
propio `ALTER` (comprobado: 60/60 chunks). En el ORM la columna se declara con
`Computed(..., persisted=True)` para que SQLAlchemy nunca intente escribirla.

**Por qué GIN.** Es un índice invertido (término → filas que lo contienen), justo lo
que necesita el operador `@@`. Con 60 filas el planificador prefiere un *seq scan*.
Desactivándolo comprobamos que el índice se usa (`Bitmap Index Scan on
ix_chunks_content_tsv`).

### Decisión: `english`, no `spanish`

El enunciado dice que los presupuestos están en español, pero el dataset que se
entrega (`data/budgets_sample.json`) está **en inglés**. La configuración de *text
search* decide el *stemming* (reducir cada palabra a su raíz) y las *stopwords*
(palabras vacías que no se indexan). Por eso tiene que coincidir con el idioma del
**texto**, no con el del equipo:

| Configuración | `to_tsvector` de "Integrations with payment gateways and the shopping cart for subscriptions" |
|---|---|
| `english` | `'cart' 'gateway' 'integr' 'payment' 'shop' 'subscript'` |
| `spanish` | `'and' 'cart' 'for' 'gateways' 'integrations' 'payment' 'shopping' 'subscriptions' 'the' 'with'` |

Con `spanish`, las palabras inglesas no se reducen a su raíz y las *stopwords*
inglesas se indexan como si significaran algo. Prueba directa: el término
*integrating* encuentra **7 chunks con `english` y 0 con `spanish`**. Los nombres
propios y las siglas (Stripe, PSD2, HL7/FHIR) pasan casi intactos con cualquiera de
las dos configuraciones, y son justo lo que la rama léxica viene a encontrar.

**Regla:** la consulta tiene que usar la misma configuración que la columna
(`websearch_to_tsquery('english', ...)`). Si no, documento y consulta se reducen a
raíces distintas y las coincidencias se pierden sin ningún error visible.

### Hallazgo para el paso 2: AND frente a OR

`websearch_to_tsquery` une todos los términos con **AND**. Una consulta del tamaño de
una descripción de proyecto ("Telemedicine platform for patient appointment
scheduling and video consultations with HL7/FHIR integration and clinical records")
devuelve **0 chunks**: ningún fragmento contiene todas las palabras. Para que la rama
léxica aporte algo hay que pasar a semántica **OR** y dejar que `ts_rank` premie a los
chunks que coinciden en más términos (y en los más raros).

---

## Paso 2 — Rama léxica y fusión RRF

### Piezas y dónde viven

| Pieza | Archivo | Qué hace |
|---|---|---|
| Rama léxica | `app/generation/rag/store/repository.py` → `ChunkStore.search_lexical` | Busca en `content_tsv` con una consulta OR y ordena por `ts_rank` |
| Filtros compartidos | `_structural_filters` (mismo archivo) | Las dos ramas filtran por sector, año y tipo de chunk de la misma forma |
| Fusión | `app/generation/rag/retrieval/fusion.py` | RRF puro: `Σ 1/(k + rank)`, sin I/O |
| Búsqueda híbrida | `app/generation/rag/retrieval/pipeline.py` → `retrieve()` | Ejecuta las dos ramas en paralelo y las fusiona; mismo contrato que `search_chunks` |

### Decisiones

**1. Consulta OR construida por Postgres (no en Python).** `websearch_to_tsquery` exige
que el chunk contenga **todas** las palabras (AND), así que una descripción de
proyecto no encuentra nada. Construimos un OR a partir de `to_tsvector(consulta)`:

```sql
(SELECT string_agg(quote_literal(lexeme), ' | ')
   FROM unnest(tsvector_to_array(to_tsvector('english', :q))) AS lexeme)::tsquery
-- "Telemedicine platform with HL7/FHIR integration and clinical records"
--   → 'clinic' | 'hl7/fhir' | 'integr' | 'platform' | 'record' | 'telemedicin'
```

¿Por qué en SQL? Porque así la consulta pasa por **el mismo analizador y la misma
configuración** que la columna. Postgres trata `HL7/FHIR` como **un solo lexema**
(`'hl7/fhir'`): si partiéramos las palabras en Python buscaríamos `hl7 | fhir` y no
encontraríamos esos chunks. Las *stopwords* desaparecen. Una consulta formada solo por
*stopwords* da NULL y no encuentra nada, sin error.

**2. Las dos ramas aplican los mismos filtros estructurales.** Si no, la fusión
mezclaría candidatos de poblaciones distintas.

**3. Paralelismo con una sesión por rama.** Una `AsyncSession` ejecuta una sola
sentencia a la vez. Con una sesión compartida las ramas irían una detrás de otra. Con
dos sesiones y `asyncio.gather`, la latencia de la híbrida es la de la rama más lenta,
no la suma de las dos.

**4. Cada chunk lleva su distancia coseno real.** La rama léxica también calcula
la distancia (es barato, porque tenemos el vector de la consulta). Así no hace falta
ningún valor de relleno para los chunks que solo encuentra la rama léxica.

**5. El *soft-fail* sigue dependiendo del umbral semántico.** La consulta OR
encuentra cualquier chunk que comparta una sola palabra común ("platform"), así que
un acierto léxico por sí solo no demuestra relevancia. Si ningún chunk queda
semánticamente cerca, la híbrida devuelve `low_confidence=true` igual que la
vectorial, en lugar de generar la estimación sobre ruido de palabras clave.

**6. `ts_rank` no es BM25.** No tiene IDF: una palabra rara ("Stripe") no pesa más
que una común. Para RRF da igual, porque solo usa el **orden**. Aun así, explica por
qué la rama léxica puede subir chunks que solo comparten palabras genéricas.

### Cómo se elige el modo (reproducible)

| Vía | Cómo |
|---|---|
| Configuración | `RETRIEVAL_SEARCH_MODE=vector\|hybrid` (por defecto `vector`, igual que en la S09) |
| Petición | `"search_mode": "hybrid"` en `POST /v1/retrieval/search` y en `/v1/estimate/stages/retrieve` |
| Código o script | `retrieve(search_mode="hybrid", ...)` (lo usará el script de medición del paso 4) |

`RRF_K=60` y `RETRIEVAL_RECALL_TOP_K=50` (candidatos de cada rama antes de la fusión)
también se configuran por entorno.

### Primera observación con datos reales (todavía no es la medición)

| Consulta | `vector` (top-5 por presupuesto) | `hybrid` |
|---|---|---|
| Telemedicina + HL7/FHIR | 009, 009, 009, 009, 012 | igual |
| Banca + OAuth2/PSD2 | 001, 001, 001, 001, **003** | 001, 001, 001, 001, **016** |

En la segunda consulta la híbrida **cambia un presupuesto relevante (003) por uno no
relevante (016, core banking)**. La rama léxica premia las palabras compartidas
("banking", "platform") sin saber cuál discrimina más. La tabla del paso 4 dirá si
esto es la excepción o la norma.

Dos notas para el paso 4:
- La primera llamada tarda 72 ms y las siguientes menos de 10 (arranque de
  conexiones). Hay que medir en caliente y con la mediana.
- El top-5 puede contener **varios chunks del mismo presupuesto**. Hay que decidir si
  precision@5 se calcula por chunk o por presupuesto distinto.

## Paso 3 — Recuperar 50 y reordenar a top-k con el cross-encoder

### Qué hace

`retrieve(..., rerank=True)` convierte cualquiera de los dos modos en
*recall-then-rerank*:

1. **Recall amplio.** El modo (vector o híbrido) devuelve `RETRIEVAL_RECALL_TOP_K` (50)
   candidatos en lugar de `top_k`. Sin rerank se sigue pidiendo exactamente `top_k`:
   en ese caso el orden del modo *es* la respuesta.
2. **Rerank.** El cross-encoder puntúa cada par `(consulta, chunk)` y se quedan los
   `top_k` mejores. Cada chunk lleva su `rerank_score`.

Así salen las cuatro configuraciones del paso 4 sin tocar código:

| | sin rerank | con rerank |
|---|---|---|
| **vector** | A | C |
| **hybrid** | B | D |

### Cómo se activa

| Dónde | Cómo |
|---|---|
| Configuración | `RERANKER_ENABLED=true` (por defecto `false`) |
| Petición | `"rerank": true` en `POST /v1/retrieval/search` y en `/v1/estimate/stages/retrieve` |
| Código o script | `retrieve(rerank=True, ...)` |

### Decisiones

- **Inferencia en un hilo (`asyncio.to_thread`).** El cross-encoder ocupa la CPU unos
  2,5 s. En el bucle de eventos bloquearía todas las peticiones del servidor durante ese
  tiempo.
- **Un único reranker por proceso** (`get_reranker()` en `dependencies.py`, con
  `lru_cache`). Construirlo no cuesta nada: el modelo se carga en el primer uso.
- **Si el reranker falla, se mantiene el orden del recall** (recortado a `top_k`) y se
  registra `rag_rerank_failed_using_recall_order`. El reranker mejora el orden, pero no
  es imprescindible para dar una respuesta. Para que el fallo no pase desapercibido, los
  chunks quedan con `rerank_score = None`, y el script de medición debe rechazar esas
  ejecuciones.
- **Con soft-fail no se llama al reranker.** Si no hay candidatos, no hay nada que
  reordenar.
- **El texto que ve el cross-encoder es `query_text`.** En el endpoint de búsqueda es la
  consulta tal cual; en el estimador es el texto ya reformulado (`search_text`).
- **Volumen `hf_cache`** en `docker-compose.yml`, montado en
  `/home/appuser/.cache/huggingface`. Los pesos ocupan 471 MB y así sobreviven a un
  `--force-recreate`. El Dockerfile crea esa carpeta con dueño `appuser`. Si no, el
  volumen se crearía con dueño root y la descarga fallaría por permisos.
- **Log `rag_rerank_done`** con `promoted_from_below_top_k`: cuántos de los `top_k`
  finales no estaban en el `top_k` del recall. Es la medida directa de cuánto cambió
  el orden el cross-encoder.

### Primeras observaciones con datos reales

Mismas dos consultas que en el paso 2, con `top_k=5` (los números son el sufijo del id
de presupuesto):

| Consulta | A vector | B hybrid | C vector+rerank | D hybrid+rerank |
|---|---|---|---|---|
| Telemedicina | 009×4, 012 | 009×4, 012 | 009×4, 012 | 009×4, 012 |
| Banca PSD2 | 001×4, 003 | 001×4, 002 | 001×4, **016** | 001×4, **016** |

Tres hallazgos que condicionan el paso 4:

1. **C y D salen idénticos, y es por el tamaño del corpus.** Hay 60 chunks y el recall
   es de 50. El cross-encoder ve casi todo el corpus en los dos modos, así que el modo de
   recall apenas importa. En un corpus real (miles de chunks) el recall sí decide qué
   candidatos llegan al reranker. Conviene decirlo en las conclusiones y, como
   experimento extra, medir también con un recall más estrecho (por ejemplo 20).
2. **Latencia.** En caliente, el rerank de 50 pares tarda unos **2,5 s** en CPU
   (16 núcleos). Los chunks miden 483 caracteres de media y algunos llegan a 7.700; el
   modelo los corta a 512 tokens. La búsqueda sin rerank tarda menos de 40 ms: el
   cross-encoder multiplica la latencia por más de 50. La **primera** llamada suma
   ~15 s de carga del modelo, así que la medición tiene que calentar antes de medir.
3. **El 5.º puesto tiene puntuación negativa** (−3,4 en telemedicina y −7,9 en banca).
   El cross-encoder considera ese chunk irrelevante, pero se devuelve porque `top_k`
   obliga a rellenar 5 puestos. Un umbral sobre `rerank_score` lo evitaría, pero queda
   fuera del alcance del ejercicio. Lo menciono en las conclusiones.
