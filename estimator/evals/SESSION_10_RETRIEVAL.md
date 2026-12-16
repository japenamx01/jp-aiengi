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

## Paso 4 — Golden set y medición de las configuraciones A/B/C/D

### Golden set (`evals/retrieval_golden_set.json`)

**Criterio escrito antes de ejecutar nada.** La relevancia es binaria y se juzga por
**presupuesto**. Un presupuesto es relevante si al menos uno de sus componentes
implementa una capacidad que la consulta pide explícitamente, y lo hace con la
suficiente precisión para que un estimador lo citara como referencia histórica de esa
capacidad. Compartir sector o una palabra genérica (*platform*, *dashboard*, *audit*) no
basta. Anoté leyendo los componentes de los 17 presupuestos. Cada consulta incluye
también los casos dudosos que dejé fuera y el porqué (`borderline_not_relevant`).

| Id | Tipo | Qué pone a prueba | Relevantes |
|---|---|---|---|
| Q1 | Términos exactos (PSD2, Berlin Group, SCA) | La rama léxica debería brillar | 001 |
| Q2 | Términos exactos (HL7 FHIR) con varios presupuestos | Diversidad: 3 presupuestos relevantes | 009, 010, 012 |
| Q3 | Palabras clave del dominio (pagos) | Caso "fácil" de control | 003, 006 |
| Q4 | Paráfrasis sin términos compartidos | La rama vectorial debería brillar | 007, 014 |
| Q5 | Transcripción larga **en español**, estilo reunión | Consulta realista del producto | 006, 008 |

### Métricas (`scripts/measure_retrieval.py`)

- **precision@5 por chunk**: fracción de los 5 chunks cuyo presupuesto es relevante.
  Se divide entre 5 aunque vuelvan menos: una respuesta corta no se premia. Techo medio
  del golden set: 0,96, porque Q1 solo tiene 4 chunks relevantes en todo el corpus.
- **budget recall@5**: fracción de los presupuestos relevantes que aparecen en el top-5.
  Detecta lo que la precisión no ve: cuatro chunks del mismo presupuesto dan 0,8 de
  precisión aunque falten los otros presupuestos relevantes.
- **Latencia**: mediana de `retrieve()` en caliente. El embedding de la consulta se
  calcula una sola vez por consulta, porque cuesta lo mismo en todas las
  configuraciones y solo añadiría ruido de red. Antes de medir se ejecuta cada par
  (consulta, config) una vez sin cronometrar, para cargar el modelo y abrir las
  conexiones; después se mide 5 veces y se toma la mediana.
- **El script aborta** si una configuración con rerank devuelve chunks sin
  `rerank_score`, es decir, si el reranker falló y se usó el orden del recall: en ese
  caso estaría midiendo A/B con el nombre de C/D.
- Además de A/B/C/D hay **C20 y D20** (recall de 20), porque con 60 chunks un recall de
  50 es casi el corpus entero.

Reproducir (dentro del contenedor; el JSON se copia fuera porque el contenedor corre
como `appuser` y no puede escribir en la carpeta montada):

```bash
docker compose exec -e PYTHONPATH=/app estimator \
  python scripts/measure_retrieval.py --json /tmp/retrieval_results.json
docker compose cp estimator:/tmp/retrieval_results.json evals/
```

### Resultado 1 — configuración de producción (umbral de distancia 0,6)

`evals/retrieval_results.json`

| Config | Modo | Rerank | precision@5 | budget recall@5 | Latencia mediana |
|---|---|---|---|---|---|
| **A** | vector | no | 0,80 | 0,93 | 3 ms |
| **B** | hybrid | no | **0,84** | **1,00** | 5 ms |
| **C** | vector | sí (recall 50) | 0,80 | 0,93 | 126 ms |
| **D** | hybrid | sí (recall 50) | 0,80 | 0,83 | 1.554 ms |
| C20 | vector | sí (recall 20) | 0,80 | 0,93 | 132 ms |
| D20 | hybrid | sí (recall 20) | 0,84 | 0,83 | 1.406 ms |

| Consulta | A | B | C | D |
|---|---|---|---|---|
| Q1 términos exactos | 0,4 | 0,6 | 0,4 | 0,8 |
| Q2 HL7 FHIR, 3 relevantes | 1,0 | 1,0 | 1,0 | 1,0 |
| Q3 pagos | 1,0 | 1,0 | 1,0 | 1,0 |
| Q4 paráfrasis | 1,0 | 1,0 | 1,0 | 0,8 |
| Q5 transcripción ES | 0,6 | 0,6 | 0,6 | 0,4 |

Con el umbral 0,6, la rama vectorial devuelve **solo 3 chunks** en Q1 y Q5: el resto
queda por encima de la distancia máxima. Eso tiene dos efectos:
- A y C pierden precisión por respuesta corta.
- En C, el reranker apenas tiene candidatos que reordenar (por eso tarda 126 ms y no
  2,5 s).

La híbrida no tiene ese límite en la rama léxica, así que rellena el top-5.

### Resultado 2 — sin umbral (2,0), para aislar el efecto del reranker

`evals/retrieval_results_no_threshold.json`

| Config | Modo | Rerank | precision@5 | budget recall@5 | Latencia mediana |
|---|---|---|---|---|---|
| **A** | vector | no | **0,96** | 0,93 | 4 ms |
| **B** | hybrid | no | 0,92 | **1,00** | 5 ms |
| **C** | vector | sí (recall 50) | 0,80 | 0,83 | 2.526 ms |
| **D** | hybrid | sí (recall 50) | 0,80 | 0,83 | 2.535 ms |
| C20 | vector | sí (recall 20) | 0,88 | 0,93 | 708 ms |
| D20 | hybrid | sí (recall 20) | 0,84 | 0,83 | 1.403 ms |

| Consulta | A | B | C | D |
|---|---|---|---|---|
| Q1 | 0,8 (techo) | 0,8 | 0,8 | 0,8 |
| Q2 | 1,0 | 1,0 | 1,0 | 1,0 |
| Q3 | 1,0 | 1,0 | 1,0 | 1,0 |
| Q4 | 1,0 | 1,0 | 0,8 | 0,8 |
| Q5 | 1,0 | 0,8 | **0,4** | **0,4** |

### Qué se ve

1. **La híbrida gana en cobertura y en términos exactos.** Es la única configuración
   con budget recall 1,00 en las dos tablas. En Q2 trae los tres presupuestos
   relevantes (010, 012, 009), mientras que la vectorial sin rerank (A) nunca trae el 012
   (de-identification). En Q1 con umbral sube de 0,4 a 0,6 porque rellena con chunks
   del 001 que la vectorial descartaba. El precio es pequeño: +2 ms. Sin umbral pierde
   un punto en Q5, la transcripción en español: la rama léxica usa stemming inglés y
   empareja palabras sueltas.
2. **El reranker empeora este corpus, y casi todo el daño viene de Q5.** Con la
   transcripción larga, el cross-encoder pone primero a `016` (core banking). El
   diagnóstico:
   - **Con la transcripción completa (179 tokens) todas las puntuaciones quedan planas**
     (entre −4,3 y −6,6). El modelo no distingue y gana el chunk más largo (016, de
     7.700 caracteres), porque es el que más texto aporta al límite de 512 tokens.
   - **Con la misma petición resumida en una frase, ordena bien:** 006 queda primero
     (−1,4) y 016 al fondo (−6,7).
   - **Conclusión:** el cross-encoder (entrenado en mMARCO con consultas cortas) necesita
     consultas cortas. En el flujo real del estimador ya recibe el texto **reformulado**
     (`search_text`), no la transcripción en bruto. Esta medición usa la consulta tal
     cual, que es el peor caso.
3. **El reranker también reduce la diversidad.** En Q2 convierte el "010, 012, 009, 009,
   010" de B en "009 ×4, 012" (D): acierta el presupuesto más relevante, pero pierde el 010. Por
   eso el budget recall baja de 1,00 a 0,83.
4. **Con este corpus, C ≈ D.** Con recall 50 sobre 60 chunks, el reranker ve casi todo
   en los dos modos. Con recall 20 el modo vuelve a importar (C20 0,88 frente a D20
   0,84), y además la latencia baja a la mitad o menos.
5. **Latencia.** Sin rerank, todo está por debajo de 6 ms. Con rerank sobre 50
   candidatos son unos 2,5 s en CPU: entre 500 y 600 veces más. Con recall 20 baja a
   0,7–1,4 s. Ningún escenario con rerank es apto para búsqueda interactiva en CPU, pero
   en el flujo de estimación (donde el LLM tarda decenas de segundos) es asumible.
6. **Advertencia sobre el tamaño de la muestra.** Son 5 consultas y 60 chunks: la
   diferencia entre 0,80 y 0,84 es **un solo chunk**. Sirve para ver tendencias y
   mecanismos (como el de Q5), no para afirmar que una configuración es "un 5 % mejor".

### Contraste con el golden set del instructor (`upstream/session_10`)

Ejecuté su golden set (5 consultas cortas en inglés, muy parecidas a los
`project_summary`) con **mi** pipeline y mi script:

| Config | precision@5 (umbral 0,6) | budget recall@5 | precision@5 (sin umbral) |
|---|---|---|---|
| A vector | **0,92** | **0,80** | **0,92** |
| B hybrid | 0,88 | 0,70 | 0,88 |
| C vector + rerank | 0,92 | 0,70 | 0,92 |
| D hybrid + rerank | 0,92 | 0,70 | 0,92 |

Con consultas que se parecen tanto al texto indexado, la vectorial ya está en el techo
y nada la supera. Ni la híbrida ni el reranker aportan precisión; los dos bajan algo la
cobertura de presupuestos.

## Paso 5 — Conclusiones

En este corpus (17 presupuestos, 60 chunks) **la búsqueda vectorial sola ya está cerca
del techo**, y ninguna técnica avanzada la mejora de forma clara.

- **La híbrida aporta cobertura, no precisión.** En mi golden set es la única
  configuración que recupera todos los presupuestos relevantes (budget recall 1,00
  frente a 0,93). Lo consigue gracias a términos exactos como *HL7 FHIR* o *PSD2*, que
  el embedding diluye, y cuesta unos 2 ms más. Con las consultas cortas del instructor,
  en cambio, la cobertura baja (0,80 → 0,70).
- **El reranker no mejoró la precisión en ninguno de los dos golden sets** y multiplica
  la latencia por ~500 (≈2,5 s en CPU con 50 candidatos).
  - Con la transcripción larga en español la empeora: sus puntuaciones quedan planas y
    gana el chunk más largo.
  - Tiende a llenar el top-5 con chunks de un solo presupuesto.
- **Recomendación para el estimador:**
  - modo **híbrido sin rerank** por defecto;
  - el cross-encoder solo con la consulta **reformulada** (corta), con un recall de ~20
    y tras volver a medir sobre un corpus mayor, donde el recall inicial sí deja fuera
    documentos relevantes y el reranker tiene algo que rescatar.
- **Limitación honesta:** son 5 consultas y la diferencia entre 0,80 y 0,84 es un solo
  chunk. Los números señalan mecanismos (cobertura léxica, consultas largas, concentración
  del reranker), no ganancias porcentuales fiables.

## Comparación con la solución del instructor (`upstream/session_10`, ff6b16b)

Revisada solo al final, como acordamos.

| Tema | Instructor | Esta implementación | Comentario |
|---|---|---|---|
| Migración | `english`, columna generada + GIN | Igual | Coinciden; también él detectó que el corpus está en inglés |
| Consulta léxica | `plainto_tsquery` (**AND** de todas las palabras) | **OR** de los lexemas, construido en SQL | Con AND, una consulta larga no encuentra ningún chunk y la híbrida se reduce a la vectorial (hallazgo del paso 1) |
| Ranking léxico | `ts_rank_cd` (densidad de cobertura) | `ts_rank` | Para RRF solo importa el orden; diferencia menor |
| Ejecución de las ramas | Secuencial, una sesión | En paralelo, una sesión por rama | Latencia ≈ la rama más lenta, no la suma |
| Soft-fail | `low_confidence` solo si no hay ningún resultado | Ligado al umbral **semántico** | Con OR, una coincidencia léxica sola no garantiza relevancia |
| Tamaño tras el rerank | `rerank_top_n` fijo (5), aparte de `top_k` | Corta a `top_k` | El suyo devuelve 5 aunque se pida 10 |
| Interruptores | Settings + override en Redis en caliente (`RuntimeRetrievalConfig` + API) | Settings + campo por petición | El suyo permite cambiarlo en directo desde la UI; el mío permite reproducir A/B/C/D por petición |
| Fallo del reranker | La excepción se propaga | Vuelve al orden del recall, el log lo avisa y el script de medición aborta | — |
| Golden set | Consultas cortas en inglés, criterio amplio (p. ej. 007 relevante para un storefront) | Criterio escrito y estricto; incluye una paráfrasis y una transcripción en español | Su set favorece a la vectorial; el mío mete a prueba los casos difíciles |
| Latencia | Media | Mediana en caliente, con calentamiento previo | La media se dispara con la carga del modelo |
