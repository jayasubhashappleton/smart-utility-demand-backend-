import io
import os
import json
import logging
import asyncio
import datetime
import warnings
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA

from core.config import settings
from mlops.versioning import model_version_manager
from mlops.tracker import MLOpsTracker
from services.storage import storage_service

logger = logging.getLogger("ModelTrainer")

# =====================================================================
# Pipeline Length Features & Targets (Extra Trees Regressor)
# =====================================================================
PIPELINE_FEATURES: List[str] = [
    # Time
    'year',
    # Ward characteristics
    'ward_area_km2',
    # Population
    'population_total',
    'households_total',
    'population_density',
    # Land use
    'builtup_area_km2',
    'builtup_percentage',
    'water_percentage',
    # Buildings
    'building_count',
    'building_residential_count',
    'building_commercial_count',
    'building_institutional_count',
    'building_industrial_count',
    'total_building_area_km2',
    'average_building_area_km2',
    'average_floors',
    'building_density',
]

PIPELINE_TARGETS: List[str] = [
    'water_pipeline_length_km',
    'sewer_pipeline_length_km'
]


def ensure_pipeline_features_sync(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures all 17 features required by the Extra Trees pipeline are present.
    Derives standard municipal baseline features if not explicitly present in dataset,
    while SimpleImputer(strategy='median') inside the pipeline provides resilient fallback.
    """
    df = df.copy()
    if 'population_density' not in df.columns:
        df['population_density'] = df['population_total'] / np.maximum(df['ward_area_km2'], 0.001)
    if 'water_percentage' not in df.columns:
        df['water_percentage'] = np.clip(100.0 - df['builtup_percentage'] - 15.0, 1.0, 20.0)
    if 'building_count' not in df.columns:
        df['building_count'] = df['households_total'] * 0.92
    if 'building_residential_count' not in df.columns:
        df['building_residential_count'] = df['building_count'] * 0.82
    if 'building_commercial_count' not in df.columns:
        df['building_commercial_count'] = df['building_count'] * 0.12
    if 'building_institutional_count' not in df.columns:
        df['building_institutional_count'] = df['building_count'] * 0.04
    if 'building_industrial_count' not in df.columns:
        df['building_industrial_count'] = df['building_count'] * 0.02
    if 'total_building_area_km2' not in df.columns:
        df['total_building_area_km2'] = df['builtup_area_km2'] * 0.70
    if 'average_building_area_km2' not in df.columns:
        df['average_building_area_km2'] = df['total_building_area_km2'] / np.maximum(df['building_count'], 1)
    if 'average_floors' not in df.columns:
        df['average_floors'] = np.clip(1.5 + (df['population_density'] / 5000.0) * 0.5, 1.2, 4.0)
    if 'building_density' not in df.columns:
        df['building_density'] = df['building_count'] / np.maximum(df['ward_area_km2'], 0.01)
    return df



def _fit_safe_arima_trajectory(series_vals: np.ndarray, steps: int) -> np.ndarray:
    """
    Fits ARIMA(1,1,0) trajectory with fallback to linear trend if series has variance/order issues.
    """
    clean_vals = [float(v) for v in series_vals if pd.notna(v) and np.isfinite(v)]
    if len(clean_vals) < 2:
        val = clean_vals[0] if clean_vals else 0.0
        return np.full(steps, max(0.0, val))

    diffs = np.diff(clean_vals)
    if np.all(diffs == 0) or np.var(clean_vals) < 1e-6:
        return np.full(steps, max(0.0, clean_vals[-1]))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(clean_vals, order=(1, 1, 0), trend='t')
            res = model.fit()
            forecast = res.forecast(steps=steps)
            arr = np.asarray(forecast, dtype=float)
            if np.all(np.isfinite(arr)):
                return np.clip(arr, 0.0, None)
    except Exception:
        pass

    # Fallback to robust linear regression slope
    x = np.arange(len(clean_vals))
    slope, intercept = np.polyfit(x, clean_vals, 1)
    future_x = np.arange(len(clean_vals), len(clean_vals) + steps)
    trend = slope * future_x + intercept
    return np.clip(trend, 0.0, None)


def _compute_arima_trajectories_sync(
    df: pd.DataFrame,
    horizon_years: List[int],
    targets: List[str]
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Precomputes ARIMA(1,1,0) trajectories per ward for all targets across horizon years.
    """
    steps = len(horizon_years)
    by_ward = {ward_no: grp.sort_values(by='year') for ward_no, grp in df.groupby('ward_no', sort=False)}
    all_ward_nos = sorted(by_ward.keys())

    def _solve_ward(w_no: int) -> Tuple[int, Dict[str, np.ndarray]]:
        grp = by_ward[w_no]
        w_dict = {}
        for tgt in targets:
            vals = grp[tgt].values if tgt in grp.columns else np.array([0.0])
            w_dict[tgt] = _fit_safe_arima_trajectory(vals, steps=steps)
        return w_no, w_dict

    trajectories: Dict[int, Dict[str, np.ndarray]] = {}
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as executor:
        for w_no, w_dict in executor.map(_solve_ward, all_ward_nos):
            trajectories[w_no] = w_dict
    return trajectories


class ModelTrainer:
    """
    Handles model training, artifact serialization, ARIMA trajectory precomputation,
    and manifest generation for versioned deployments.
    """

    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = models_dir or settings.MODELS_DIR
        self._train_lock = asyncio.Lock()
        self.tracker = MLOpsTracker()

    def train_final_models_sync(
        self,
        df: pd.DataFrame,
        features: List[str],
        targets: List[str]
    ) -> Dict[str, Any]:
        """
        Trains Multi-Output RandomForest & XGBoost on 100% of historical data,
        precomputes multi-target ARIMA trajectories, versions artifacts in models_{start_year}_{end_year},
        and updates the active_model.json pointer.
        """
        years = sorted(df['year'].unique()) if 'year' in df.columns else [2017, 2025]
        start_year = int(years[0]) if years else 2017
        end_year = int(years[-1]) if years else 2025

        version_name = f"models_{start_year}_{end_year}"

        X = df[features].fillna(0)
        y = df[targets].fillna(0)

        logger.info(f"Training MultiOutput RandomForest (n=100) on {len(df)} samples...")
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)
        rf.fit(X, y)

        logger.info(f"Training MultiOutput XGBoost (n=100, lr=0.1) on {len(df)} samples...")
        xgb = MultiOutputRegressor(XGBRegressor(n_estimators=100, random_state=42, learning_rate=0.1, n_jobs=2))
        xgb.fit(X, y)

        # Train Extra Trees Pipeline for water and sewer pipeline length forecasting
        logger.info(f"Training Extra Trees Regressor Pipeline (n=300) for pipeline length forecasting on {len(df)} samples...")
        df_pipe = ensure_pipeline_features_sync(df)
        X_pipe = df_pipe[PIPELINE_FEATURES]
        y_pipe = df_pipe[PIPELINE_TARGETS].fillna(0.0)

        extra_trees = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', ExtraTreesRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1
            ))
        ])
        extra_trees.fit(X_pipe, y_pipe)

        # Precompute ARIMA trajectories for all targets
        sim_years = list(range(end_year + 1, end_year + 1 + settings.SIMULATION_HORIZON_YEARS))
        logger.info(f"Computing ARIMA trajectories for {len(df['ward_no'].unique()) if 'ward_no' in df else 64} wards over {len(sim_years)} horizon years...")
        arima_trajectories = _compute_arima_trajectories_sync(df, sim_years, targets)

        manifest = {
            "version": version_name,
            "start_year": start_year,
            "end_year": end_year,
            "targets": targets,
            "features": features,
            "pipeline_features": PIPELINE_FEATURES,
            "pipeline_targets": PIPELINE_TARGETS,
            "trained_at": datetime.datetime.utcnow().isoformat(),
            "sample_count": len(df)
        }

        # Cloud-Native Direct-to-S3 Upload (Zero Local Disk Requirement)
        if storage_service.is_configured:
            logger.info(f"Uploading model artifacts directly to S3: s3://{storage_service.bucket}/models/{version_name}/...")
            # 1. Serialize in-memory to BytesIO
            rf_buf = io.BytesIO()
            joblib.dump(rf, rf_buf)
            storage_service.upload_bytes_to_s3_sync(f"models/{version_name}/random_forest_model.joblib", rf_buf.getvalue())

            xgb_buf = io.BytesIO()
            joblib.dump(xgb, xgb_buf)
            storage_service.upload_bytes_to_s3_sync(f"models/{version_name}/xgboost_model.joblib", xgb_buf.getvalue())

            et_buf = io.BytesIO()
            joblib.dump(extra_trees, et_buf)
            storage_service.upload_bytes_to_s3_sync(f"models/{version_name}/extra_trees_pipeline.joblib", et_buf.getvalue())

            arima_buf = io.BytesIO()
            joblib.dump({"horizon_years": sim_years, "trajectories": arima_trajectories}, arima_buf)
            storage_service.upload_bytes_to_s3_sync(f"models/{version_name}/arima_trajectories.joblib", arima_buf.getvalue())

            storage_service.upload_bytes_to_s3_sync(
                f"models/{version_name}/manifest.json",
                json.dumps(manifest, indent=2).encode("utf-8"),
                content_type="application/json"
            )
            logger.info(f"Direct S3 upload completed for version {version_name}.")
        else:
            # Fallback to local disk if S3 credentials not provided
            version_dir = os.path.join(self.models_dir, version_name)
            os.makedirs(version_dir, exist_ok=True)
            joblib.dump(rf, os.path.join(version_dir, "random_forest_model.joblib"))
            joblib.dump(xgb, os.path.join(version_dir, "xgboost_model.joblib"))
            joblib.dump(extra_trees, os.path.join(version_dir, "extra_trees_pipeline.joblib"))
            joblib.dump({"horizon_years": sim_years, "trajectories": arima_trajectories}, os.path.join(version_dir, "arima_trajectories.joblib"))
            with open(os.path.join(version_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

        # Update active_model.json pointer via version manager (Cloud Metadata Pointer)
        model_version_manager.set_active_model(
            version_name=version_name,
            version_dir=f"s3://{storage_service.bucket}/models/{version_name}/" if storage_service.is_configured else os.path.join(self.models_dir, version_name),
            start_year=start_year,
            end_year=end_year
        )

        logger.info(f"Trained & versioned multi-output models -> {version_name}")
        return {
            "RandomForest": rf,
            "XGBoost": xgb,
            "ExtraTrees": extra_trees,
            "arima_trajectories": arima_trajectories,
            "version_name": version_name,
            "version_dir": f"s3://{storage_service.bucket}/models/{version_name}/" if storage_service.is_configured else os.path.join(self.models_dir, version_name),
            "manifest": manifest
        }

    async def train_final_models(
        self,
        df: pd.DataFrame,
        features: List[str],
        targets: List[str]
    ) -> Dict[str, Any]:
        """
        Async single-flight wrapper to train models off the event loop.
        """
        async with self._train_lock:
            return await asyncio.to_thread(
                self.train_final_models_sync,
                df,
                features,
                targets
            )


model_trainer = ModelTrainer()
