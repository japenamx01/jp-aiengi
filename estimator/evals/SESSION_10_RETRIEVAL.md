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
