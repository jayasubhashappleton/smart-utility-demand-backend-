"""
Model Registry Database Helper Layer
Manages querying, registering, and atomic status updates in Supabase `models` table.
"""

import logging
from typing import Optional, Dict, Any, List

logger = logging.getLogger("GeoUtilityModelQueries")


async def register_new_model(
    conn_mgr,
    model_name: str,
    start_year: int,
    end_year: int,
    csv_route: str,
    rf_route: str,
    xgb_route: str,
    arima_route: str,
    manifest_route: str,
    extra_trees_route: Optional[str] = None,
    mlflow_run_id: Optional[str] = None,
    mlflow_experiment_id: Optional[str] = None,
    mlflow_artifact_uri: Optional[str] = None
) -> Dict[str, Any]:
    """
    Registers newly promoted version in `models` table inside an atomic transaction.
    Deactivates any currently active model and marks the new model as active.
    Includes MLflow run and experiment lineage pointers.
    """
    et_route = extra_trees_route or f"models/{model_name}/extra_trees_pipeline.joblib"
    async with conn_mgr.get_conn() as conn:
        async with conn.transaction():
            # 1. Flip previous active model to inactive (status remains ACTIVE/ARCHIVED)
            await conn.execute("UPDATE models SET is_active = FALSE WHERE is_active = TRUE")

            # 2. Insert new model with auto-incremented M- sequence and MLflow tracking metadata
            row = await conn.fetchrow("""
                INSERT INTO models (
                    model_name, start_year, end_year, csv_route,
                    rf_route, xgb_route, arima_route, extra_trees_route, manifest_route,
                    is_active, status, mlflow_run_id, mlflow_experiment_id, mlflow_artifact_uri
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, TRUE, 'ACTIVE', $10, $11, $12)
                ON CONFLICT (model_name) DO UPDATE SET
                    start_year = EXCLUDED.start_year,
                    end_year = EXCLUDED.end_year,
                    csv_route = EXCLUDED.csv_route,
                    rf_route = EXCLUDED.rf_route,
                    xgb_route = EXCLUDED.xgb_route,
                    arima_route = EXCLUDED.arima_route,
                    extra_trees_route = COALESCE(EXCLUDED.extra_trees_route, models.extra_trees_route),
                    manifest_route = EXCLUDED.manifest_route,
                    is_active = TRUE,
                    status = 'ACTIVE',
                    mlflow_run_id = COALESCE(EXCLUDED.mlflow_run_id, models.mlflow_run_id),
                    mlflow_experiment_id = COALESCE(EXCLUDED.mlflow_experiment_id, models.mlflow_experiment_id),
                    mlflow_artifact_uri = COALESCE(EXCLUDED.mlflow_artifact_uri, models.mlflow_artifact_uri)
                RETURNING m_id, model_name, start_year, end_year, csv_route,
                          rf_route, xgb_route, arima_route, extra_trees_route, manifest_route, is_active, status, created_at,
                          mlflow_run_id, mlflow_experiment_id, mlflow_artifact_uri
            """, model_name, start_year, end_year, csv_route, rf_route, xgb_route, arima_route, et_route, manifest_route,
               mlflow_run_id, mlflow_experiment_id, mlflow_artifact_uri)

            return dict(row) if row else {}


async def get_active_model(conn_mgr) -> Optional[Dict[str, Any]]:
    """
    Fetches the currently active model record from Supabase PostgreSQL.
    If table is empty (e.g. wiped/dropped), triggers auto-reconciliation from S3.
    """
    async with conn_mgr.get_conn() as conn:
        row = await conn.fetchrow("""
            SELECT m_id, model_name, start_year, end_year, csv_route,
                   rf_route, xgb_route, arima_route, extra_trees_route, manifest_route, is_active, status, created_at,
                   mlflow_run_id, mlflow_experiment_id, mlflow_artifact_uri
            FROM models
            WHERE is_active = TRUE
            ORDER BY created_at DESC
            LIMIT 1
        """)
        if row:
            return dict(row)

        # Check total count in models table
        total_count = await conn.fetchval("SELECT count(*) FROM models;")
        if total_count == 0:
            logger.warning("Supabase models table is empty! Triggering S3 Self-Healing Auto-Reconciliation...")
            reconciled = await reconcile_models_from_s3(conn_mgr)
            if reconciled:
                return reconciled

        return None


async def reconcile_models_from_s3(conn_mgr) -> Optional[Dict[str, Any]]:
    """
    Self-Healing Engine:
    Discovers all models physically present in S3, reconstructs the models table in Supabase,
    and activates the highest version model.
    """
    from services.storage import storage_service
    s3_versions = await storage_service.scan_s3_model_versions()
    if not s3_versions:
        logger.warning("No model versions discovered in S3 to reconcile.")
        return None

    logger.info(f"Discovered {len(s3_versions)} model versions in S3. Reconciling Supabase models table...")
    
    # Reset m_id_seq so reconciled models start cleanly at M-1
    async with conn_mgr.get_conn() as conn:
        try:
            await conn.execute("ALTER SEQUENCE m_id_seq RESTART WITH 1;")
            logger.info("models table sequence reset to start at M-1 for S3 reconciliation.")
        except Exception:
            pass

    latest_rec = None

    for idx, v in enumerate(s3_versions):
        is_latest = (idx == len(s3_versions) - 1)
        rec = await register_new_model(
            conn_mgr=conn_mgr,
            model_name=v["model_name"],
            start_year=v["start_year"],
            end_year=v["end_year"],
            csv_route=v["csv_route"],
            rf_route=v["rf_route"],
            xgb_route=v["xgb_route"],
            arima_route=v["arima_route"],
            manifest_route=v["manifest_route"],
            extra_trees_route=v.get("extra_trees_route") or f"models/{v['model_name']}/extra_trees_pipeline.joblib"
        )
        if is_latest:
            latest_rec = rec
            logger.info(f"Self-healed & activated model '{v['model_name']}' in Supabase registry.")

    return latest_rec


async def rollback_active_model(conn_mgr) -> Dict[str, Any]:
    """
    Rolls back the latest active model:
    - Finds the current active model.
    - Activates the immediately preceding model.
    - Hard-deletes the rolled-back model record from Supabase `models` table.
    """
    async with conn_mgr.get_conn() as conn:
        async with conn.transaction():
            current_active = await conn.fetchrow("""
                SELECT m_id, model_name, start_year, end_year, csv_route,
                       rf_route, xgb_route, arima_route, extra_trees_route, manifest_route,
                       mlflow_run_id, mlflow_experiment_id, mlflow_artifact_uri
                FROM models
                WHERE is_active = TRUE
                LIMIT 1
            """)

            if not current_active:
                raise ValueError("No active model found in registry to rollback.")

            # Find previous valid model
            prev_model = await conn.fetchrow("""
                SELECT m_id, model_name, start_year, end_year, csv_route,
                       rf_route, xgb_route, arima_route, extra_trees_route, manifest_route,
                       mlflow_run_id, mlflow_experiment_id, mlflow_artifact_uri
                FROM models
                WHERE m_id != $1
                ORDER BY created_at DESC
                LIMIT 1
            """, current_active["m_id"])

            if not prev_model:
                raise ValueError("Cannot rollback: No previous valid model found in database.")

            # Activate previous model
            await conn.execute("""
                UPDATE models
                SET is_active = TRUE, status = 'ACTIVE'
                WHERE m_id = $1
            """, prev_model["m_id"])

            # Hard-delete current rolled-back model from models table (Clean registry)
            await conn.execute("""
                DELETE FROM models
                WHERE m_id = $1
            """, current_active["m_id"])

            return {
                "rolled_back_model": dict(current_active),
                "restored_model": dict(prev_model)
            }
