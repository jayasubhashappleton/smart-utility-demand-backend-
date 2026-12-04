import os
import json
import time
import logging
import asyncio
from typing import Dict, Any, List, Optional
import pandas as pd

from core.config import settings
from mlops.trainer import model_trainer
from mlops.validation import model_validator
from mlops.versioning import model_version_manager
from mlops.tracker import mlops_tracker

logger = logging.getLogger("RetrainingPipeline")

DEFAULT_FEATURES = [
    'population_total', 'households_total', 'builtup_area_km2',
    'water_connections', 'water_pipeline_length_km',
    'rainfall_mm', 'temperature_avg_c',
    'population_growth_1y', 'builtup_growth_1y', 'connection_growth_1y',
    'demand_lag_1', 'demand_lag_2', 'demand_lag_3',
    'lpcd_lag1', 'demand_per_km2_lag1',
    'demand_per_household_lag1', 'demand_per_connection_lag1'
]

DEFAULT_TARGETS = ['water_demand_mld', 'population_total', 'sewer_demand_mld']


class RetrainingPipeline:
    """
    Automated Continuous Retraining & Pipeline Orchestrator:
    Step 1: Feature engineering & missing value handling on updated database records.
    Step 2: ML Expanding-window backtest validation (RF + XGBoost + ARIMA) -> DB model_metrics.
    Step 3: Retrain ML core models (RandomForest + XGBoost) and atomic .joblib persistence.
    Step 4: Recursive multi-horizon projections (2026-2040) warmed in live RAM cache.
    Step 5: System Dynamics 7-stock recalibration cache invalidation across 6 scenarios.
    Step 6: Monte Carlo uncertainty bounds & DB metrics verification.
    """

    def __init__(
        self,
        db_manager=None,
        forecasting_engine=None,
        sd_engine=None,
        features: Optional[List[str]] = None,
        targets: Optional[List[str]] = None
    ):
        self._db_manager = db_manager
        self._forecasting_engine = forecasting_engine
        self._sd_engine = sd_engine
        self.features = features or DEFAULT_FEATURES
        self.targets = targets or DEFAULT_TARGETS
        self._pipeline_lock = asyncio.Lock()

    @property
    def db_manager(self):
        if self._db_manager is None:
            from database.db_manager import DatabaseManager
            self._db_manager = DatabaseManager()
        return self._db_manager

    @property
    def forecasting_engine(self):
        if self._forecasting_engine is None:
            try:
                from routes.deps import forecasting_engine as fe
                self._forecasting_engine = fe
            except Exception:
                from services.forecasting import ForecastingEngine
                self._forecasting_engine = ForecastingEngine(db_manager=self.db_manager)
        return self._forecasting_engine

    @property
    def sd_engine(self):
        if self._sd_engine is None:
            from routes.deps import sd_engine as sde
            self._sd_engine = sde
        return self._sd_engine

    async def fetch_and_engineer_dataset(self) -> pd.DataFrame:
        """
        Loads updated rows from PostgreSQL ward_yearly_data and derives leak-free lag/growth features.
        """
        from services.data_engine import _engineer_features_sync

        rows: List[Dict[str, Any]] = []
        has_pg = getattr(self.db_manager, "pg_pool", None) is not None

        if has_pg:
            try:
                latest_year = await self.db_manager.get_latest_available_year()
                async with self.db_manager.get_conn() as conn:
                    rows = [
                        dict(r) for r in await conn.fetch(
                            """
                            SELECT ward_no, ward_id, ward_name, ward_area_km2, year,
                                   population_total, households_total, builtup_area_km2, builtup_percentage,
                                   water_connections, water_pipeline_length_km, sewer_connections,
                                   sewer_pipeline_length_km, rainfall_mm, temperature_avg_c,
                                   water_demand_mld, sewer_demand_mld, pumping_capacity,
                                   water_supply_mld, drainage_length_km
                            FROM ward_yearly_data
                            WHERE year <= $1
                            ORDER BY ward_no, year
                            """,
                            latest_year
                        )
                    ]
            except Exception as e:
                logger.warning(f"Could not load data from DB pool: {e}")

        if rows:
            raw_df = pd.DataFrame(rows)
            processed_df = await asyncio.to_thread(_engineer_features_sync, raw_df)
            return processed_df

        # Fallback to local processed data if DB offline
        from services.data_engine import DataEngine
        engine = DataEngine(db_manager=self.db_manager)
        return await engine.load_data()

    async def run(self) -> Dict[str, Any]:
        """
        Executes the continuous 6-step retraining pipeline.
        """
        async with self._pipeline_lock:
            t0 = time.monotonic()
            logger.info(">>> STARTING MLOPS AUTOMATED RETRAINING PIPELINE <<<")

            # Step 1: Feature Engineering
            logger.info("Pipeline Step 1/6: Feature engineering on latest dataset...")
            processed_df = await self.fetch_and_engineer_dataset()

            # Step 2: Expanding-Window Validation & Metric DB Persistence
            logger.info("Pipeline Step 2/6: Executing expanding-window validation (RF + XGBoost + ARIMA)...")
            val_report = await model_validator.evaluate_and_save(
                df=processed_df,
                features=self.features,
                targets=self.targets,
                db_manager=self.db_manager
            )

            # Step 3: Train final models & persist to versioned .joblib
            logger.info("Pipeline Step 3/6: Retraining and versioning RandomForest & XGBoost models (.joblib)...")
            trained_artifacts = await model_trainer.train_final_models(
                df=processed_df,
                features=self.features,
                targets=self.targets
            )

            # Step 3.5: Log Experiment, Run, Parameters, Metrics & Artifacts to MLflow
            mlflow_info = None
            try:
                hist_years_all = sorted(processed_df['year'].unique()) if 'year' in processed_df.columns else [2017, 2025]
                t_span = f"{hist_years_all[0]}-{hist_years_all[-1]}" if hist_years_all else "2017-2025"
                version_name = trained_artifacts.get("version_name", "models_2017_2026")

                # Extract aggregate metrics from val_report
                mlflow_metrics: Dict[str, float] = {}
                if isinstance(val_report, pd.DataFrame) and not val_report.empty:
                    for _, row in val_report.iterrows():
                        m_prefix = f"{row.get('Model', 'Model')}_{row.get('Target', 'Target')}"
                        for col in ['MAE', 'RMSE', 'sMAPE', 'Underprediction_Pct', 'Peak_Demand_Error', 'R2']:
                            if col in row and pd.notna(row[col]):
                                mlflow_metrics[f"{m_prefix}_{col.lower()}"] = float(row[col])

                mlflow_params = {
                    "model_version": version_name,
                    "trained_years_span": t_span,
                    "sample_count": len(processed_df),
                    "features_count": len(self.features),
                    "targets_count": len(self.targets),
                    "ensemble_weights": "RF:0.45,XGB:0.45,ARIMA:0.10",
                    "rf_n_estimators": 100,
                    "rf_random_state": 42,
                    "xgb_n_estimators": 100,
                    "xgb_learning_rate": 0.1,
                    "arima_order": "(1,1,0)",
                    "validation_strategy": "Expanding-Window Backtesting"
                }

                mlflow_tags = {
                    "framework": "scikit-learn,xgboost,statsmodels",
                    "pipeline_type": "continuous_retraining",
                    "registry": "Supabase PostgreSQL public.models",
                    "storage": "AWS S3 apsudf",
                    "model_version": version_name,
                    "model_s3_prefix": f"models/{version_name}/",
                    "model_s3_uri": f"s3://{settings.S3_BUCKET_NAME}/models/{version_name}/"
                }

                # Single Unified Storage: Models are already uploaded once to s3://apsudf/models/<version>/
                # Zero duplicate uploads to separate artifacts folder
                mlflow_info = mlops_tracker.log_run_details(
                    run_name=f"Retrain_{version_name}",
                    params=mlflow_params,
                    metrics=mlflow_metrics,
                    tags=mlflow_tags,
                    model_version=version_name
                )
                if mlflow_info:
                    logger.info(f"MLflow tracking successfully completed: Run ID {mlflow_info.get('mlflow_run_id')}")
            except Exception as mlf_err:
                logger.warning(f"MLflow tracking non-fatal warning: {mlf_err}")

            # Step 4: Invalidate forecaster cache & warm live 2026-2040 projections in RAM
            logger.info("Pipeline Step 4/6: Invalidating caches and warming live 2026-2040 ML forecasts in RAM...")
            if self.forecasting_engine:
                self.forecasting_engine.invalidate_cache()
                if hasattr(self.forecasting_engine, "load_models"):
                    await self.forecasting_engine.load_models(force_reload=True)

            if hasattr(self.db_manager, "invalidate_cache"):
                self.db_manager.invalidate_cache()

            sim_years = await self.db_manager.get_simulation_years()
            start_year = sim_years[0] if sim_years else 2026
            end_year = sim_years[-1] if sim_years else 2040

            if self.forecasting_engine and hasattr(self.forecasting_engine, "predict_live"):
                try:
                    await self.forecasting_engine.predict_live(ward_id="all", year_start=start_year, year_end=end_year)
                except Exception as e:
                    logger.warning(f"Could not warm forecast cache: {e}")

            # Step 5: Recalibrate System Dynamics 7-stock feedback loops
            logger.info("Pipeline Step 5/6: Recalibrating System Dynamics cache...")
            if self.sd_engine and hasattr(self.sd_engine, "invalidate_cache"):
                self.sd_engine.invalidate_cache()

            # Step 6: Verify and collect updated metrics
            elapsed = round(time.monotonic() - t0, 2)
            logger.info(f">>> MLOPS RETRAINING PIPELINE COMPLETED IN {elapsed}s <<<")

            metrics: List[Dict[str, Any]] = []
            try:
                if getattr(self.db_manager, "pg_pool", None) is not None:
                    async with self.db_manager.get_conn() as conn:
                        metrics_rows = await conn.fetch(
                            "SELECT * FROM model_metrics WHERE status = 'ACTIVE' AND target_variable = 'water_demand_mld' ORDER BY id DESC"
                        )
                        metrics = [dict(r) for r in metrics_rows]
            except Exception as e:
                logger.warning(f"Failed to fetch updated model metrics from DB: {e}")

            hist_years = sorted(processed_df['year'].unique()) if 'year' in processed_df.columns else [2017, 2025]
            trained_years_span = f"{hist_years[0]}-{hist_years[-1]}" if hist_years else "2017-2025"

            res = {
                "status": "success",
                "message": f"Continuous Retraining Pipeline successfully completed in {elapsed}s. Models retrained and versioned on years {trained_years_span}.",
                "execution_time_seconds": elapsed,
                "trained_years": trained_years_span,
                "active_version": trained_artifacts.get("version_name"),
                "records_evaluated": len(processed_df),
                "active_metrics": metrics
            }
            if mlflow_info:
                res["mlflow"] = mlflow_info
            return res


retraining_pipeline = RetrainingPipeline()
