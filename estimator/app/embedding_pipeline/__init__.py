"""Embedding pipeline: budget JSON -> structural chunks -> OpenAI vectors -> pgvector.

NOTA: Sesión 07 generaba los vectores en memoria; la Sesión 08 los persiste en
PostgreSQL + pgvector y añade la búsqueda semántica. Es el "R" de RAG sin la
"AG" todavía: recuperar chunks parecidos, sin pasárselos aún al LLM.

    schemas.py  -> contratos HTTP (presupuestos, ingesta, búsqueda)
    chunker.py  -> 1 componente del presupuesto = 1 chunk, con cabecera del padre
    embedder.py -> llama a text-embedding-3-small en lotes, con reintentos
    store.py    -> SQL: insertar documento/chunks y buscar por distancia coseno
    ingest.py   -> la ingesta en UNA transacción (duplicado -> 409, fallo -> rollback)
    router.py   -> POST /embeddings/ingest y POST /search

El esquema de la BD está en app/db/models.py y lo crea Alembic (alembic/).
"""
