"""Alembic environment (async template) for the pgvector schema — Session 8.

NOTA: Alembic versiona el esquema igual que git versiona el código: cada
migración en versions/ es un paso (upgrade/downgrade) y la tabla
``alembic_version`` de la BD recuerda en cuál está. ``alembic upgrade head``
aplica los pasos pendientes.

Generado con ``alembic init -t async alembic`` y adaptado en tres puntos
(marcados con NOTA): URL desde la configuración de la app, ``target_metadata``
de nuestros modelos y el tipo ``vector`` registrado en la reflexión.
"""

import asyncio
from logging.config import fileConfig

import pgvector.sqlalchemy
from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import get_settings
from app.db.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# NOTA (1): la URL sale de DATABASE_URL (pydantic-settings: variable de entorno
# o .env), la MISMA que usa la app: en compose apunta a "postgres", desde el
# host a "localhost". Si quien invoca ya fijó una URL (los tests apuntan a la BD
# de pruebas así), se respeta.
if not config.get_main_option("sqlalchemy.url"):
    config.set_main_option("sqlalchemy.url", get_settings().DATABASE_URL)

# NOTA (2): los modelos de app/db/models.py. Con esto ``alembic check`` y
# ``revision --autogenerate`` comparan modelos contra la BD real.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a connection (``alembic upgrade head --sql``)."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    # NOTA (3): al leer el esquema de la BD (reflexión), SQLAlchemy no conoce el
    # tipo "vector" de pgvector y lo vería como NullType: ``alembic check``
    # creería que la columna cambió y generaría migraciones fantasma. Registrarlo
    # en ischema_names le enseña a mapear "vector" -> pgvector.sqlalchemy.Vector.
    connection.dialect.ischema_names["vector"] = pgvector.sqlalchemy.Vector
    context.configure(connection=connection, target_metadata=target_metadata)

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Open an async engine and run the (sync) migration code on its connection.

    NOTA: las migraciones de Alembic son código síncrono; ``run_sync`` las
    ejecuta sobre una conexión asyncpg. NullPool: proceso de vida corta, no
    merece la pena mantener conexiones abiertas.
    """
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
