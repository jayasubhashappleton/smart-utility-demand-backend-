"""
MLflow Enterprise Tracker Service (Supabase PostgreSQL + AWS S3)
Integrates MLflow experiment tracking, parameter & metric logging, model signatures,
and S3 artifact persistence without interfering with existing public schema tables.
"""

import os
import json
import logging
from typing import Dict, Any, Optional
import mlflow
from core.config import settings

logger = logging.getLogger("MLOpsTracker")


class MLOpsTracker:
    def __init__(self):
        self.experiment_name = settings.MLFLOW_EXPERIMENT_NAME
        self.schema = settings.MLFLOW_SCHEMA
        self._is_configured = False
        self._experiment_id = None
        self._init_tracking()

    def _init_tracking(self):
        """Initializes MLflow backend tracking store (Supabase) and S3 artifact store."""
        try:
            # 1. Ensure AWS credentials for S3 artifact store
            if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
                os.environ["AWS_ACCESS_KEY_ID"] = settings.AWS_ACCESS_KEY_ID
                os.environ["AWS_SECRET_ACCESS_KEY"] = settings.AWS_SECRET_ACCESS_KEY
                os.environ["AWS_DEFAULT_REGION"] = settings.AWS_REGION

            # 2. Configure Supabase PostgreSQL with mlflow search_path
            pg_url = settings.SUPABASE_DB_URL
            if pg_url:
                if pg_url.startswith("postgresql://"):
                    sa_url = pg_url.replace("postgresql://", "postgresql+psycopg2://", 1)
                else:
                    sa_url = pg_url

                # Direct MLflow tables to the dedicated `mlflow` schema
                delimiter = "&" if "?" in sa_url else "?"
                tracking_uri = f"{sa_url}{delimiter}options=-c%20search_path%3D{self.schema}"
                mlflow.set_tracking_uri(tracking_uri)

                # Set or create experiment pointing to S3 artifact location
                exp = mlflow.get_experiment_by_name(self.experiment_name)
                if exp is None:
                    self._experiment_id = mlflow.create_experiment(
                        name=self.experiment_name,
                        artifact_location=settings.MLFLOW_ARTIFACT_LOCATION
                    )
                else:
                    self._experiment_id = exp.experiment_id

                mlflow.set_experiment(self.experiment_name)
                self._is_configured = True
                logger.info(f"MLflow Tracker configured successfully! Experiment: {self.experiment_name} (ID: {self._experiment_id})")
        except Exception as e:
            logger.warning(f"MLflow Tracker initialization warning: {e}. Falling back to standard logging.")
            self._is_configured = False

    @property
    def is_configured(self) -> bool:
        return self._is_configured

    def start_training_run(self, run_name: str, tags: Optional[Dict[str, Any]] = None):
        """Starts an MLflow active run context."""
        if not self._is_configured:
            return None
        try:
            return mlflow.start_run(run_name=run_name, tags=tags)
        except Exception as e:
            logger.warning(f"Could not start MLflow run: {e}")
            return None

    def log_run_details(
        self,
        run_name: str,
        params: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[Dict[str, Any]] = None,
        artifacts: Optional[Dict[str, str]] = None,
        text_artifacts: Optional[Dict[str, str]] = None,
        model_version: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Executes a single tracked run logging parameters, metrics, tags, and model references.
        Points artifact_uri directly to the unified s3://<bucket>/models/<version>/ prefix.
        Returns a dict containing run_id, experiment_id, and unified artifact_uri.
        """
        if not self._is_configured:
            logger.info(f"MLOps Run Logged (local): {run_name} (Params: {len(params or {})}, Metrics: {len(metrics or {})})")
            return None

        try:
            with mlflow.start_run(run_name=run_name, tags=tags) as run:
                run_id = run.info.run_id
                exp_id = run.info.experiment_id
                
                # Point artifact URI directly to unified production models S3 prefix
                if model_version:
                    unified_artifact_uri = f"s3://{settings.S3_BUCKET_NAME}/models/{model_version}/"
                else:
                    unified_artifact_uri = run.info.artifact_uri

                # 1. Log parameters
                if params:
                    clean_params = {str(k)[:250]: str(v)[:250] for k, v in params.items() if v is not None}
                    mlflow.log_params(clean_params)

                # 2. Log metrics
                if metrics:
                    clean_metrics = {str(k)[:250]: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
                    mlflow.log_metrics(clean_metrics)

                # 3. Log text artifacts (e.g. JSON manifests, summaries)
                if text_artifacts:
                    for filename, text_content in text_artifacts.items():
                        mlflow.log_text(text_content, filename)

                # 4. Log local file artifacts (if any explicit non-duplicate artifact passed)
                if artifacts:
                    for local_path, artifact_subpath in artifacts.items():
                        if os.path.exists(local_path):
                            mlflow.log_artifact(local_path, artifact_subpath)

                logger.info(f"MLflow Run successfully tracked! Run ID: {run_id}, Experiment ID: {exp_id}, URI: {unified_artifact_uri}")
                return {
                    "mlflow_run_id": run_id,
                    "mlflow_experiment_id": exp_id,
                    "mlflow_artifact_uri": unified_artifact_uri
                }
        except Exception as e:
            logger.warning(f"Error logging run details to MLflow: {e}")
            return None

    def mark_run_rolled_back(self, run_id: str, reason: str = "Rollback executed") -> bool:
        """
        Updates tags on an existing MLflow run to indicate it was rolled back from production.
        Preserves all metrics, parameters, and loss curves in MLflow for full lineage history.
        """
        if not self._is_configured or not run_id:
            return False
        try:
            from mlflow.tracking import MlflowClient
            import datetime
            client = MlflowClient()
            client.set_tag(run_id, "deployment_status", "ROLLED_BACK")
            client.set_tag(run_id, "rolled_back_at", datetime.datetime.utcnow().isoformat())
            client.set_tag(run_id, "rollback_reason", reason)
            logger.info(f"MLflow Run {run_id} successfully tagged as ROLLED_BACK.")
            return True
        except Exception as e:
            logger.warning(f"Failed to tag MLflow run {run_id} as rolled back: {e}")
            return False


mlops_tracker = MLOpsTracker()
