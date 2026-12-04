import logging
from typing import Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from routes.deps import data_engine, retraining_pipeline, model_version_manager
from mlops.drift import drift_detector
from core.auth import require_mlops_authorized
from services.storage import storage_service

logger = logging.getLogger("GeoUtilityDataRoutes")
router = APIRouter(tags=["Data Manager & Continuous Retraining"])


@router.post(
    "/api/data/upload-and-retrain",
    dependencies=[Depends(require_mlops_authorized())]
)
async def upload_and_retrain(file: UploadFile = File(...)):
    """
    Receives multipart CSV file:
    1. Streams directly to S3 staging (zero multi-GB RAM footprint).
    2. Upserts telemetry records into PostgreSQL (ward_yearly_data).
    3. Retrains ML models.
    4. Promotes staging CSV and artifacts to versioned models folder and registers in Supabase `models` table.
    5. On any failure or crash, staging CSV is automatically purged.
    Strictly authorized ONLY for Executive Engineers (Role 2) and Developers (Role 3).
    """
    staging_key = None
    try:
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV files (.csv) are supported for telemetry ingestion.")

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Step 1: Upload to S3 Staging (protected buffer)
        staging_key = await storage_service.upload_stream_to_staging(content, file.filename)

        # Step 2: Upsert records into PostgreSQL
        upserted = await data_engine.upsert_records_from_csv(content, file.filename)

        # Step 3: Run Retraining Pipeline
        result = await retraining_pipeline.run()
        result["records_upserted"] = upserted
        result["staging_cleaned"] = True

        # Step 4: Promote staging file to versioned folder
        active_version = result.get("active_version", "models_2017_2026")
        await storage_service.promote_staging_to_version(
            staging_key=staging_key,
            version_folder=active_version,
            raw_csv_filename=file.filename
        )

        # Step 5: Register model into Supabase `models` table
        if getattr(data_engine.db_manager, "pg_pool", None) is not None:
            try:
                from database.model_queries import register_new_model
                years = [int(y) for y in result.get("trained_years", "2017-2026").split("-") if y.isdigit()]
                start_yr = years[0] if years else 2017
                end_yr = years[-1] if len(years) > 1 else 2026
                
                mlflow_meta = result.get("mlflow", {})
                m_rec = await register_new_model(
                    conn_mgr=data_engine.db_manager,
                    model_name=active_version,
                    start_year=start_yr,
                    end_year=end_yr,
                    csv_route=f"models/{active_version}/{file.filename}",
                    rf_route=f"models/{active_version}/random_forest_model.joblib",
                    xgb_route=f"models/{active_version}/xgboost_model.joblib",
                    arima_route=f"models/{active_version}/arima_trajectories.joblib",
                    extra_trees_route=f"models/{active_version}/extra_trees_pipeline.joblib",
                    manifest_route=f"models/{active_version}/manifest.json",
                    mlflow_run_id=mlflow_meta.get("mlflow_run_id"),
                    mlflow_experiment_id=str(mlflow_meta.get("mlflow_experiment_id")) if mlflow_meta.get("mlflow_experiment_id") else None,
                    mlflow_artifact_uri=mlflow_meta.get("mlflow_artifact_uri")
                )
                if m_rec:
                    result["registered_model"] = m_rec
            except Exception as e:
                logger.warning(f"Could not register model in Supabase models table: {e}")

        return result
    except HTTPException:
        if staging_key:
            await storage_service.cleanup_staging(staging_key)
        raise
    except ValueError as ve:
        if staging_key:
            await storage_service.cleanup_staging(staging_key)
        logger.warning(f"CSV Validation Error: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        if staging_key:
            await storage_service.cleanup_staging(staging_key)
        logger.error(f"Upload and retrain failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")


@router.post(
    "/api/data/rollback-latest",
    dependencies=[Depends(require_mlops_authorized())]
)
async def rollback_latest():
    """
    Rolls back only the single latest ingested year (e.g. removes 2027 while keeping 2026),
    purges its evaluation metrics and model folder, and instantly reroutes to the prior model via mlops.
    Strictly authorized ONLY for Executive Engineers (Role 2) and Developers (Role 3).
    """
    try:
        forecaster = data_engine.forecasting_engine or getattr(data_engine.db_manager, "_forecast_provider", None)
        return await model_version_manager.rollback_to_previous_version(
            db_manager=data_engine.db_manager,
            forecasting_engine=forecaster,
            retraining_pipeline=retraining_pipeline
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Rollback failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Rollback failed: {str(e)}")


@router.get(
    "/api/data/accuracy-benchmark",
    dependencies=[Depends(require_mlops_authorized())]
)
def get_accuracy_benchmark():
    """
    Returns baseline accuracy benchmarks comparing Pure ML Ensemble vs. Hybrid ML + System Dynamics.
    Strictly authorized ONLY for Executive Engineers (Role 2) and Developers (Role 3).
    """
    try:
        return data_engine.get_accuracy_benchmark()
    except Exception as e:
        logger.error(f"Failed to fetch accuracy benchmark: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to fetch accuracy benchmark: {str(e)}")


@router.get(
    "/api/data/drift-report",
    dependencies=[Depends(require_mlops_authorized())]
)
def get_drift_report():
    """
    Runs statistical drift detection (two-sample Kolmogorov-Smirnov test via scipy.stats.ks_2samp)
    on incoming/recent vs baseline utility features via dedicated MLOps drift detector.
    Strictly authorized ONLY for Executive Engineers (Role 2) and Developers (Role 3).
    """
    try:
        return drift_detector.calculate_drift_report(df=data_engine.df)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Drift report calculation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Drift report failed: {str(e)}")
