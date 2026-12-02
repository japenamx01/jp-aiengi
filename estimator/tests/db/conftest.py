"""Fixtures for integration tests against a REAL PostgreSQL + pgvector.

NOTA: el SQL de pgvector (operador <=>, tipo vector, JSONB, ON DELETE CASCADE)
no se puede simular de forma creíble con un mock ni con SQLite. Estos tests
usan el Postgres de docker compose, pero en una base de datos APARTE
(``estimator_test``) para no tocar el corpus ingestado a mano.

- Si Postgres no responde, todos los tests de tests/db/ se SALTAN (skip) en vez
  de fallar: ``uv run pytest`` sigue funcionando sin Docker.
- La BD se crea una vez y se migra con ``alembic upgrade head``: así también se
  prueba la migración, no un esquema creado con ``create_all``.
- Cada test empieza con las tablas vacías (TRUNCATE).

Para lanzarlos: ``docker compose up -d postgres`` y ``uv run pytest tests/db``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import get_settings
from app.db.database import get_db_session
from app.dependencies import get_embedder
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.main import app
from tests.embedding_pipeline.fakes import BagOfWordsOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DB_NAME = "estimator_test"


def _test_database_url() -> str:
    """TEST_DATABASE_URL if set; otherwise DATABASE_URL pointing at estimator_test."""
    explicit = os.environ.get("TEST_DATABASE_URL")
    if explicit:
        return explicit
    url = make_url(get_settings().DATABASE_URL).set(database=TEST_DB_NAME)
    return url.render_as_string(hide_password=False)


async def _ensure_database(url: str) -> None:
    """Create the test database if missing (connecting to the default one)."""
    target = make_url(url)
    # NOTA: asyncpg crudo (sin SQLAlchemy): CREATE DATABASE no puede ir dentro
    # de una transacción y aquí no queremos ninguna.
    conn = await asyncpg.connect(
        host=target.host,
        port=target.port or 5432,
        user=target.username,
        password=target.password,
        database="postgres",
        timeout=3,
    )
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1", target.database
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{target.database}"')
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def database_url() -> str:
    """Create + migrate the test database once per test run (or skip all)."""
    url = _test_database_url()
    try:
        asyncio.run(_ensure_database(url))
    except (OSError, asyncpg.PostgresError, asyncio.TimeoutError) as exc:
        pytest.skip(
            f"PostgreSQL not reachable ({type(exc).__name__}); run docker compose up -d postgres"
        )

    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", url)
    # NOTA: fixture síncrona a propósito: env.py usa asyncio.run(), que no
    # puede ejecutarse dentro de un event loop ya en marcha (el de un test async).
    command.upgrade(config, "head")
    return url


@pytest.fixture
async def session_factory(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Session factory bound to the test DB; tables emptied before each test.

    NOTA: NullPool = sin pool: cada sesión abre y cierra su conexión. Cada test
    async corre en su propio event loop y una conexión asyncpg no puede pasar de
    un loop a otro; sin pool no quedan conexiones "de otro loop" reutilizables.
    """
    engine = create_async_engine(database_url, poolclass=NullPool)
    async with engine.begin() as conn:
        # NOTA: RESTART IDENTITY reinicia los BIGSERIAL; CASCADE vacía chunks.
        await conn.execute(text("TRUNCATE documents RESTART IDENTITY CASCADE"))
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def fake_openai() -> BagOfWordsOpenAI:
    return BagOfWordsOpenAI()


@pytest.fixture
async def api(session_factory, fake_openai) -> AsyncIterator[AsyncClient]:
    """HTTP client to the app with the test DB and the bag-of-words embedder.

    NOTA: AsyncClient + ASGITransport (y no TestClient): la app corre en el
    MISMO event loop que el test, como exige asyncpg.
    """

    async def _session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _session
    app.dependency_overrides[get_embedder] = lambda: OpenAIEmbedder(fake_openai)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
    app.dependency_overrides.pop(get_db_session, None)
    app.dependency_overrides.pop(get_embedder, None)
