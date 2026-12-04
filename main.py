import os
import sys
import logging
import asyncio

import httpx
import anyio
import asyncpg
from fastapi import FastAPI, Depends, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from core.auth import get_current_user

# Set python path to find local packages
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Import shared database manager and engines
import routes.deps as deps
from routes.deps import db_manager, gis_engine, chat_orchestrator, forecasting_engine, data_engine
from routes import wards, utilities, forecasts, simulation, reports, chat, auth, data

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GeoUtilityAPI")


# Modern FastAPI Lifespan Handler (Async Pool + Shared HTTP Client)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── STARTUP: runs when server starts ──
    # Bound AnyIO threadpool tokens so heavy pandas/ML offloads don't over-allocate worker threads
    try:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 32
    except Exception:
        pass

    http_client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))
    app.state.http_client = http_client
    deps.http_client = http_client

    try:
        # Gunicorn -w 3 * max_size 15 = 45 max connections across workers
        await db_manager.open_pool(min_size=4, max_size=15, timeout=15.0)
        app.state.db_pool = db_manager.pg_pool
        await db_manager.init_supabase_database()
        await forecasting_engine.load_models()

        # Non-blocking background warmup: allows server to start immediately (< 1s)
        async def _warmup_background():
            try:
                logger.info("Starting background cache warmup for live ML predictions and chatbot RAG knowledge base...")
                await forecasting_engine.predict_live(ward_id="all")
                await chat_orchestrator.knowledge_base.ensure_loaded()
                logger.info("Background cache warmup completed successfully.")
            except Exception as bg_err:
                logger.warning(f"Background warmup encountered an issue: {bg_err}")

        asyncio.create_task(_warmup_background())
        logger.info("Startup async database connection and model loading completed. Server is ready.")
    except Exception as e:
        logger.warning(f"Startup database initialization warning: {e}")

    yield  # Server is running and handling API requests

    # ── SHUTDOWN: runs when server stops (CTRL+C) ──
    try:
        await http_client.aclose()
        deps.http_client = None
    except Exception as e:
        logger.error(f"Error closing httpx AsyncClient: {e}")

    try:
        if db_manager.pg_pool:
            await db_manager.close()
            logger.info("Supabase async connection pool closed successfully.")
    except Exception as e:
        logger.error(f"Error closing async connection pool: {e}")


app = FastAPI(
    title="GeoUtilityAI Civic Utilities API",
    description="Backend services for MTMC Smart Civic Utilities Demand Forecasting & Spatial Decision Support",
    version="2.0.0",
    lifespan=lifespan
)


@app.exception_handler(asyncpg.PostgresError)
async def postgres_exception_handler(request: Request, exc: asyncpg.PostgresError):
    """Maps PostgreSQL / asyncpg errors to clean JSON HTTP responses."""
    logger.error("PostgreSQL error on %s %s: %s", request.method, request.url.path, exc, exc_info=True)
    if isinstance(exc, asyncpg.UniqueViolationError):
        return JSONResponse(status_code=409, content={"detail": "Record already exists (unique constraint violation)."})
    if isinstance(exc, (asyncpg.ForeignKeyViolationError, asyncpg.CheckViolationError, asyncpg.NotNullViolationError)):
        return JSONResponse(status_code=400, content={"detail": "Invalid reference or constraint violation."})
    if isinstance(exc, (asyncpg.TooManyConnectionsError, asyncpg.ConnectionDoesNotExistError)):
        return JSONResponse(status_code=503, content={"detail": "Database temporarily unavailable. Please retry."})
    return JSONResponse(status_code=500, content={"detail": "Database operation failed."})


@app.exception_handler(ConnectionError)
async def connection_exception_handler(request: Request, exc: ConnectionError):
    """Returns 503 when the database connection pool is unavailable."""
    logger.error("Connection error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "Database connection unavailable. Please retry."})


@app.exception_handler(RequestValidationError)
@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: Exception):
    """Returns structured 422 JSON for invalid request payloads, parameters, or dependency schemas."""
    errors = exc.errors() if hasattr(exc, "errors") else [{"msg": str(exc)}]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Prevents unhandled exceptions from leaking stack traces or returning plain-text 500s."""
    logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, exc, exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})

# CORS configuration
allowed_origins_env = os.getenv("ALLOWED_ORIGINS")
if allowed_origins_env:
    allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
else:
    allowed_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# System Health & Root Endpoints
@app.get("/")
async def health_check():
    """Health check endpoint for DevOps monitors and Load Balancers."""
    is_connected = db_manager.pg_pool is not None
    payload = {
        "status": "healthy" if is_connected else "degraded",
        "database_connected": is_connected,
        "database_engine": "Supabase PostgreSQL (asyncpg)",
        "version": "2.0.0"
    }
    if not is_connected:
        return JSONResponse(status_code=503, content=payload)
    return payload


auth_dep = [Depends(get_current_user)]
# ─────────────────────────────────────────────────────────────
# Plug in all 8 Domain Routers (Zero frontend path changes)
# ─────────────────────────────────────────────────────────────
app.include_router(auth.router)
app.include_router(data.router)
app.include_router(wards.router, dependencies=auth_dep)
app.include_router(utilities.router, dependencies=auth_dep)
app.include_router(forecasts.router, dependencies=auth_dep)
app.include_router(simulation.router, dependencies=auth_dep)
app.include_router(reports.router, dependencies=auth_dep)
app.include_router(chat.router, dependencies=auth_dep)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENVIRONMENT", "development").lower() == "development"
    )
