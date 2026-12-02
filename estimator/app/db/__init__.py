"""Persistence layer (Session 8): PostgreSQL + pgvector via async SQLAlchemy.

NOTA: aquí solo vive "cómo se habla con la BD":

    models.py   -> tablas documents / chunks como modelos ORM
    database.py -> engine async, fábrica de sesiones y la dependencia de FastAPI

El esquema REAL lo crean las migraciones de Alembic (alembic/versions/); los
modelos describen ese mismo esquema para poder consultarlo desde Python.
"""
