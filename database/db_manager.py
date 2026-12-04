"""
GeoUtility Database Manager (Unified Async Facade)
Assembles AsyncConnectionPool, Schema DDL, and Domain Query Mixins into a single lean interface.
"""
import logging
from typing import Dict, Any, Optional

from .connection import (
    DatabaseConnection,
    get_conn,
)
from .schema import DatabaseSchema
from .ward_queries import WardQueriesMixin, invalidate_ward_cache
from .utility_queries import UtilityQueriesMixin, invalidate_utility_cache
from .forecast_queries import ForecastQueriesMixin

logger = logging.getLogger("GeoUtilityDB")


class DatabaseManager(
    WardQueriesMixin,
    UtilityQueriesMixin,
    ForecastQueriesMixin
):
    """
    Unified Async Database Manager.
    Delegates async connection pooling and DDL migrations while providing
    full access to all Ward, Utility, and Forecast domain queries.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.connection = DatabaseConnection(db_path=db_path)
        self.db_path = self.connection.db_path
        self.supabase_url = self.connection.supabase_url
        self.use_postgres = self.connection.use_postgres
        self.schema = DatabaseSchema(self.connection)
        self._forecast_provider = None

    def set_forecast_provider(self, provider: Any):
        """Registers the live ML ForecastingEngine provider for 2026-2040 queries."""
        self._forecast_provider = provider

    @property
    def pg_pool(self):
        return self.connection.pg_pool

    async def open_pool(self, min_size: int = 2, max_size: int = 12, timeout: float = 10.0):
        """Initializes and opens the async connection pool inside FastAPI lifespan."""
        return await self.connection.open_pool(min_size=min_size, max_size=max_size, timeout=timeout)

    def get_conn(self):
        """Async context manager yielding a pooled AsyncConnection."""
        return self.connection.get_conn()

    _get_connection = get_conn

    def invalidate_cache(self):
        """Clears in-memory TTL caches after dataset updates or resets."""
        invalidate_ward_cache()
        invalidate_utility_cache()
        if self._forecast_provider is not None and hasattr(self._forecast_provider, "invalidate_cache"):
            self._forecast_provider.invalidate_cache()

    async def init_supabase_database(self, force_seed: bool = False) -> Dict[str, Any]:
        """Auto-detects and provisions Supabase PostgreSQL tables and baseline data."""
        return await self.schema.init_supabase_database(force_seed=force_seed)

    async def close(self):
        """Releases all connections in the pool."""
        return await self.connection.close()


# Default singleton instance (pool is opened inside FastAPI lifespan)
db_manager = DatabaseManager()

__all__ = [
    "DatabaseManager",
    "db_manager",
    "DatabaseConnection",
    "DatabaseSchema",
    "get_conn",
]
