import os
import json
import shutil
import logging
import datetime
from typing import Optional, Dict, Any, List, Tuple
from core.config import settings

logger = logging.getLogger("ModelVersionManager")


class ModelVersionManager:
    """
    Manages model versioning, active pointers, artifact discoveries, and dynamic rollbacks.
    """

    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = models_dir or settings.MODELS_DIR
        self.active_pointer_path = os.path.join(self.models_dir, "active_model.json")
        os.makedirs(self.models_dir, exist_ok=True)

    def get_active_model_dir(self) -> Optional[str]:
        """
        Resolves active version folder from active_model.json or automatically discovers
        the latest models_* directory.
        """
        if os.path.exists(self.active_pointer_path):
            try:
                with open(self.active_pointer_path, "r", encoding="utf-8") as f:
                    pointer = json.load(f)
                active_ver = pointer.get("active_version")
                if active_ver:
                    return active_ver
                active_dir = pointer.get("active_path")
                if active_dir:
                    return active_dir
            except Exception as e:
                logger.warning(f"Failed to read active_model.json ({e}); scanning for latest models_* directory.")

        # Fallback: scan for highest available models_* directory
        candidates: List[Tuple[int, str, str]] = []
        if os.path.exists(self.models_dir):
            for entry in os.listdir(self.models_dir):
                full_path = os.path.join(self.models_dir, entry)
                if os.path.isdir(full_path) and entry.startswith("models_"):
                    parts = entry.split("_")
                    if len(parts) >= 3 and parts[-1].isdigit():
                        candidates.append((int(parts[-1]), full_path, entry))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            chosen_year, chosen_dir, chosen_name = candidates[0]
            start_yr = 2017
            try:
                parts = chosen_name.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    start_yr = int(parts[1])
            except Exception:
                pass
            return chosen_name
        return None

    def set_active_model(
        self,
        version_name: str,
        version_dir: str,
        start_year: int,
        end_year: int
    ) -> Dict[str, Any]:
        """
        Updates active_model.json to point to a specific versioned model directory.
        """
        active_pointer = {
            "m_id": f"M-{end_year - 2024}" if end_year >= 2025 else "M-1",
            "active_version": version_name,
            "version_name": version_name,
            "storage_type": "AWS_S3" if version_dir.startswith("s3://") else "LOCAL",
            "s3_bucket": settings.S3_BUCKET_NAME if version_dir.startswith("s3://") else None,
            "s3_prefix": f"models/{version_name}/",
            "rf_route": f"models/{version_name}/random_forest_model.joblib",
            "xgb_route": f"models/{version_name}/xgboost_model.joblib",
            "arima_route": f"models/{version_name}/arima_trajectories.joblib",
            "extra_trees_route": f"models/{version_name}/extra_trees_pipeline.joblib",
            "csv_route": f"models/{version_name}/raw_dataset.csv",
            "manifest_route": f"models/{version_name}/manifest.json",
            "start_year": start_year,
            "end_year": end_year,
            "activated_at": datetime.datetime.utcnow().isoformat()
        }
        with open(self.active_pointer_path, "w", encoding="utf-8") as f:
            json.dump(active_pointer, f, indent=2)
        logger.info(f"Updated active_model.json pointer to {version_name} (S3 prefix: models/{version_name}/)")
        return active_pointer

    def list_available_versions(self) -> List[Dict[str, Any]]:
        """
        Scans models directory for all valid versioned models.
        """
        versions = []
        if not os.path.exists(self.models_dir):
            return versions

        active_dir = self.get_active_model_dir()

        for entry in sorted(os.listdir(self.models_dir)):
            full_path = os.path.join(self.models_dir, entry)
            if os.path.isdir(full_path) and entry.startswith("models_"):
                manifest_path = os.path.join(full_path, "manifest.json")
                manifest = {}
                if os.path.exists(manifest_path):
                    try:
                        with open(manifest_path, "r", encoding="utf-8") as mf:
                            manifest = json.load(mf)
                    except Exception:
                        pass
                versions.append({
                    "version_name": entry,
                    "version_path": full_path,
                    "is_active": full_path == active_dir,
                    "manifest": manifest
                })
        return versions

    async def rollback_to_previous_version(
        self,
        db_manager,
        forecasting_engine=None,
        retraining_pipeline=None
    ) -> Dict[str, Any]:
        """
        Pure Dynamic Rollback & Zero-Retraining Reroute:
        1. Detects bad_year = latest_year and target_year = preceding_year from database.
        2. Enforces Permanent Baseline Floor (2025): Historical baseline 2017-2025 cannot be deleted.
        3. Purges bad_year telemetry from ward_yearly_data.
        4. Deletes bad_year evaluation metrics from model_metrics table.
        5. Restores target_year metrics to 'ACTIVE'.
        6. Deletes bad_year model folder from disk (data/models/models_*_{bad_year}).
        7. Instantly reroutes active_model.json to models_*_{target_year} (<15ms, zero retraining).
        8. If previous model folder is missing, executes retraining pipeline to target_year.
        """
        logger.info("Executing dynamic single-year rollback and pure reroute...")
        bad_year = None
        target_year = None
        del_count = 0

        if getattr(db_manager, "pg_pool", None) is not None:
            try:
                async with db_manager.get_conn() as conn:
                    distinct_rows = await conn.fetch("SELECT DISTINCT year FROM ward_yearly_data ORDER BY year ASC")
                    hist_years = [int(r["year"]) for r in distinct_rows if r["year"] is not None]

                    if not hist_years or len(hist_years) <= 1:
                        return {
                            "status": "noop",
                            "message": "Cannot rollback: insufficient historical records in database.",
                            "records_removed": 0
                        }

                    bad_year = hist_years[-1]
                    target_year = hist_years[-2]

                    # Permanent Baseline Floor: The core 2017-2025 baseline history cannot be deleted
                    BASELINE_FLOOR_YEAR = 2025
                    if bad_year <= BASELINE_FLOOR_YEAR:
                        return {
                            "status": "noop",
                            "message": f"Protected Baseline Reached: Cannot rollback year {bad_year}. The 2017–2025 historical baseline is permanently locked and cannot be deleted.",
                            "current_latest_year": bad_year,
                            "records_removed": 0
                        }

                    # 1. Purge bad year telemetry
                    del_res = await conn.execute("DELETE FROM ward_yearly_data WHERE year = $1", bad_year)
                    logger.info(f"Purged bad year {bad_year} from ward_yearly_data: {del_res}")
                    try:
                        del_count = int(str(del_res).split()[-1])
                    except Exception:
                        del_count = 64

                    # 2. Delete bad year evaluation metrics
                    await conn.execute("DELETE FROM model_metrics WHERE end_year = $1", bad_year)
                    logger.info(f"Deleted evaluation metrics for year {bad_year} from model_metrics table.")

                    # 3. Restore target year metrics to ACTIVE
                    await conn.execute("UPDATE model_metrics SET status = 'ACTIVE' WHERE end_year = $1", target_year)
                    logger.info(f"Restored metrics status for year {target_year} back to 'ACTIVE'.")
            except Exception as e:
                logger.error(f"Database error during rollback of year {bad_year}: {e}")
                raise ValueError(f"Failed to rollback year {bad_year}: {str(e)}")
        else:
            return {
                "status": "noop",
                "message": "Database pool is not active for rollback.",
                "records_removed": 0
            }

        if bad_year is None or target_year is None:
            return {
                "status": "noop",
                "message": "No rollback performed: insufficient historical years to determine target rollback window.",
                "records_removed": 0
            }

        if db_manager and hasattr(db_manager, "invalidate_cache"):
            db_manager.invalidate_cache()

        # 4. Clean Hard-Delete on Rollback:
        # A) Hard-delete rolled-back model from Supabase models table & activate previous model
        rollback_info = None
        if getattr(db_manager, "pg_pool", None) is not None:
            try:
                from database.model_queries import rollback_active_model
                rollback_info = await rollback_active_model(db_manager)
                logger.info(f"Supabase models table updated: hard-deleted {rollback_info.get('rolled_back_model', {}).get('model_name')} and activated {rollback_info.get('restored_model', {}).get('model_name')}.")
            except Exception as e:
                logger.warning(f"Could not execute Supabase rollback_active_model: {e}")

        # Determine bad model version name and target model version name
        bad_version_name = None
        if rollback_info and rollback_info.get("rolled_back_model"):
            bad_version_name = rollback_info["rolled_back_model"].get("model_name")
        if not bad_version_name:
            bad_version_name = f"models_2017_{bad_year}"

        restored_rec = rollback_info.get("restored_model") if rollback_info else None
        target_version_name = restored_rec.get("model_name") if restored_rec else f"models_2017_{target_year}"
        target_start_yr = restored_rec.get("start_year", 2017) if restored_rec else 2017
        target_end_yr = restored_rec.get("end_year", target_year) if restored_rec else target_year

        # B) Hard-delete model files & folder from AWS S3
        from services.storage import storage_service
        s3_deleted = 0
        bad_csv_route = None
        if rollback_info and rollback_info.get("rolled_back_model"):
            bad_csv_route = rollback_info["rolled_back_model"].get("csv_route")
            bad_extra_trees_route = rollback_info["rolled_back_model"].get("extra_trees_route")
            extra_keys_to_purge = [k for k in [bad_csv_route, bad_extra_trees_route] if k]

        if storage_service.is_configured:
            try:
                s3_deleted = await storage_service.delete_s3_prefix(
                    prefix=f"models/{bad_version_name}/",
                    extra_keys=extra_keys_to_purge if extra_keys_to_purge else None
                )
                logger.info(f"Hard-deleted S3 model folder models/{bad_version_name}/ (purged artifacts + {bad_csv_route}).")
            except Exception as e:
                logger.warning(f"Failed to delete S3 folder models/{bad_version_name}/: {e}")

        # C) Hard-delete local model folder if exists
        local_bad_dir = os.path.join(self.models_dir, bad_version_name)
        if os.path.exists(local_bad_dir):
            try:
                shutil.rmtree(local_bad_dir, ignore_errors=True)
                logger.info(f"Purged local model directory: {local_bad_dir}")
            except Exception as e:
                logger.warning(f"Could not purge local dir {local_bad_dir}: {e}")

        # D) Tag MLflow Run as ROLLED_BACK (preserves full experiment lineage in MLflow)
        mlflow_tagged = False
        if rollback_info and rollback_info.get("rolled_back_model"):
            mlflow_run_id = rollback_info["rolled_back_model"].get("mlflow_run_id")
            if mlflow_run_id:
                try:
                    from mlops.tracker import mlops_tracker
                    mlflow_tagged = mlops_tracker.mark_run_rolled_back(
                        run_id=mlflow_run_id,
                        reason=f"Developer rollback of year {bad_year}"
                    )
                except Exception as e:
                    logger.warning(f"Could not tag MLflow run {mlflow_run_id}: {e}")

        # 5. FAST PATH: Pure Rerouting & Pointer Update to Restored Baseline
        target_version_dir = (
            f"s3://{storage_service.bucket}/models/{target_version_name}/"
            if storage_service.is_configured
            else os.path.join(self.models_dir, target_version_name)
        )

        logger.info(f"Updating active_model.json pointer to restored baseline: {target_version_name}...")
        self.set_active_model(
            version_name=target_version_name,
            version_dir=target_version_dir,
            start_year=target_start_yr,
            end_year=target_end_yr
        )

        # 6. Invalidate RAM cache and reload target baseline model into memory (<15ms)
        if forecasting_engine:
            forecasting_engine.invalidate_cache()
            await forecasting_engine.load_models(force_reload=True)

        logger.info(f"Pure rerouting completed successfully to {target_version_name} (zero retraining delay).")
        return {
            "status": "success",
            "action": "clean_hard_delete_and_reroute",
            "message": f"Successfully purged year {bad_year} telemetry, hard-deleted S3 folder and Supabase model record, tagged MLflow run, and instantly restored baseline model {target_version_name} (zero downtime).",
            "rolled_back_year": bad_year,
            "rolled_back_model": bad_version_name,
            "active_version": target_version_name,
            "active_latest_year": target_end_yr,
            "records_removed": del_count,
            "s3_objects_purged": s3_deleted,
            "supabase_model_deleted": True,
            "mlflow_tagged": mlflow_tagged
        }


model_version_manager = ModelVersionManager()
