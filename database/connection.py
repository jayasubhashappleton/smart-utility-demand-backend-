"""
Database Connection Layer (Pure Supabase PostgreSQL — Async asyncpg)
Exclusively manages asyncpg.Pool to Supabase Cloud.
"""
import os
import asyncio
import logging
import urllib.parse
from contextlib import asynccontextmanager
from typing import Optional, AsyncIterator

try:
    import asyncpg
except ImportError:
    asyncpg = None

try:
    from core.config import settings
except ImportError:
    settings = None

logger = logging.getLogger("GeoUtilityDB")

_active_pool: Optional["asyncpg.Pool"] = None

_LIBPQ_ONLY_PARAMS = {
    "connect_timeout",
    "keepalives",
    "keepalives_idle",
    "keepalives_interval",
    "keepalives_count",
    "target_session_attrs",
}


def _clean_asyncpg_dsn(dsn: str) -> str:
    """Strips libpq-only query parameters that asyncpg rejects in the DSN string."""
    parsed = urllib.parse.urlsplit(dsn)
    if not parsed.query:
        return dsn
    filtered = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _LIBPQ_ONLY_PARAMS
    ]
    new_query = urllib.parse.urlencode(filtered)
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment)
    )


class DatabaseConnection:
    """
    Central async connection manager:
    Exclusively connects to Supabase PostgreSQL using asyncpg.Pool.
    Works natively on Windows ProactorEventLoop, SelectorEventLoop, and Linux uvloop.
    """
    def __init__(self, db_path: str = None):
        if not os.getenv("SUPABASE_DB_URL"):
            from dotenv import load_dotenv
            for cand in [
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env")),
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
            ]:
                if os.path.exists(cand):
                    load_dotenv(cand, override=True)

        self.supabase_url = os.getenv("SUPABASE_DB_URL") or os.getenv("DATABASE_URL")
        if settings and hasattr(settings, "SUPABASE_DB_URL") and settings.SUPABASE_DB_URL:
            self.supabase_url = settings.SUPABASE_DB_URL

        if not self.supabase_url:
            raise ValueError("SUPABASE_DB_URL environment variable is missing in .env.")

        if asyncpg is None:
            raise ImportError("asyncpg is required for async Supabase PostgreSQL connection.")

        self.db_path = None
        self.use_postgres = True
        self.pg_pool: Optional["asyncpg.Pool"] = None
        self.pool_dsn = _clean_asyncpg_dsn(self.supabase_url)

    async def open_pool(
        self,
        min_size: int = 2,
        max_size: int = 12,
        timeout: float = 10.0,
    ) -> "asyncpg.Pool":
        """
        Creates and opens the asyncpg connection pool inside the FastAPI lifespan.
        Sets statement_cache_size=0 for Supabase transaction-mode pooler (port 6543).
        """
        global _active_pool
        if self.pg_pool is not None:
            return self.pg_pool

        last_error = None
        for attempt in range(1, 4):
            pool = None
            try:
                pool = await asyncpg.create_pool(
                    dsn=self.pool_dsn,
                    min_size=min_size,
                    max_size=max_size,
                    timeout=timeout,
                    command_timeout=60.0,
                    statement_cache_size=0,
                )
                self.pg_pool = pool
                _active_pool = pool
                logger.info(
                    f"DatabaseConnection initialized asyncpg.Pool "
                    f"(min_size={min_size}, max_size={max_size}, timeout={timeout})."
                )
                return self.pg_pool
            except Exception as e:
                last_error = e
                if pool is not None:
                    try:
                        await pool.close()
                    except Exception:
                        pass
                logger.warning(f"Async pool open attempt {attempt}/3 failed: {e}. Retrying in 2 seconds...")
                await asyncio.sleep(2)

        logger.error(f"FATAL: Failed to connect to Supabase PostgreSQL after 3 attempts: {last_error}")
        raise ConnectionError(f"Could not connect to Supabase PostgreSQL: {last_error}")

    @asynccontextmanager
    async def get_conn(self) -> AsyncIterator["asyncpg.Connection"]:
        """
        Async context manager that borrows a connection from asyncpg.Pool,
        runs inside a transaction (commits on success, rolls back on error),
        and returns it to the pool.
        """
        if not self.pg_pool:
            raise ConnectionError("Supabase PostgreSQL async connection pool is not initialized.")

        async with self.pg_pool.acquire() as conn:
            async with conn.transaction():
                yield conn

    # Backward-compatible aliases
    get_connection = get_conn
    _get_connection = get_conn

    async def close(self):
        """Cleanly closes all active async pool connections."""
        global _active_pool
        if self.pg_pool:
            try:
                await self.pg_pool.close()
                logger.info("Supabase async connection pool closed successfully.")
            except Exception as e:
                logger.error(f"Error closing async connection pool: {e}")
            finally:
                if _active_pool is self.pg_pool:
                    _active_pool = None
                self.pg_pool = None


@asynccontextmanager
async def get_conn() -> AsyncIterator["asyncpg.Connection"]:
    """
    Standalone async context manager / FastAPI dependency yielding a pooled
    asyncpg Connection inside a transaction (statement_cache_size=0).
    """
    if not _active_pool:
        raise ConnectionError("Supabase PostgreSQL async connection pool is not initialized.")

    async with _active_pool.acquire() as conn:
        async with conn.transaction():
            yield conn
