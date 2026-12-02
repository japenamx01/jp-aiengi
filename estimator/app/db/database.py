"""Async engine, session factory and the FastAPI dependency ``get_db_session``.

NOTA: por qué async (asyncpg) y no síncrono: /embeddings/ingest y /search están
en el camino de cada petición. Con un driver async, mientras Postgres responde
el event loop sigue atendiendo otras peticiones en vez de quedarse bloqueado.

Patrón: UN engine por proceso (tiene el pool de conexiones, es caro de crear) y
UNA ``AsyncSession`` por petición (barata, no se comparte entre peticiones).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings


@lru_cache
def get_engine() -> AsyncEngine:
    """Process-wide engine (singleton, same trick as ``get_llm_wrapper``).

    NOTA: crear el engine NO abre conexiones; la primera se abre al ejecutar la
    primera query. Por eso la app arranca aunque Postgres no esté levantado (los
    endpoints de estimación no lo necesitan) y solo fallan las rutas que lo usan.
    ``pool_pre_ping`` comprueba la conexión antes de usarla: si Postgres se
    reinició, se descarta la conexión muerta en vez de devolver un error.
    """
    return create_async_engine(get_settings().DATABASE_URL, pool_pre_ping=True)


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    # NOTA: expire_on_commit=False: tras el commit los objetos siguen legibles
    # (p. ej. document.id para la respuesta) sin lanzar otra query. En async, una
    # recarga implícita fuera de await fallaría con MissingGreenlet.
    return async_sessionmaker(get_engine(), expire_on_commit=False)


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one session per request, always closed afterwards.

    NOTA: la sesión no abre transacción por sí misma; cada endpoint decide su
    frontera con ``async with session.begin()``. Los tests sustituyen esta
    dependencia por una sesión contra la BD de pruebas.
    """
    async with get_session_factory()() as session:
        yield session
