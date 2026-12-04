import os
import time
import json
import uuid
import datetime
import asyncio
import logging
import warnings
import joblib
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from core.config import settings
from database.db_manager import DatabaseManager
from mlops.versioning import model_version_manager
from services.storage import storage_service
from database.model_queries import get_active_model
from mlops.trainer import (
    ModelTrainer,
    model_trainer,
    _fit_safe_arima_trajectory,
    _compute_arima_trajectories_sync,
    PIPELINE_FEATURES,
    PIPELINE_TARGETS,
    ensure_pipeline_features_sync,
)
from mlops.validation import (
    ModelValidator,
    model_validator,
    calculate_smape,
    calculate_underprediction_pct,
    calculate_peak_demand_error,
    _median_positive_growth,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ForecastingEngine")


def calculate_smape(y_true, y_pred) -> float:
    """Calculates symmetric Mean Absolute Percentage Error (sMAPE)."""
    y_t = np.array(y_true, dtype=float)
    y_p = np.array(y_pred, dtype=float)
    denominator = (np.abs(y_t) + np.abs(y_p)) / 2.0
    diff = np.abs(y_t - y_p)
    mask = denominator > 0
    if not np.any(mask):
        return 0.0
    smape = np.zeros_like(denominator)
    smape[mask] = 100.0 * (diff[mask] / denominator[mask])
    return float(np.mean(smape))


def calculate_underprediction_pct(y_true, y_pred) -> float:
    """Calculates percentage of instances where model underpredicted demand."""
    y_t = np.array(y_true, dtype=float)
    y_p = np.array(y_pred, dtype=float)
    under = (y_p < y_t).sum()
    return float(100.0 * under / len(y_t)) if len(y_t) > 0 else 0.0


def calculate_peak_demand_error(y_true, y_pred) -> float:
    """Calculates relative error at the peak demand observation."""
    y_t = np.array(y_true, dtype=float)
    y_p = np.array(y_pred, dtype=float)
    if len(y_t) == 0:
        return 0.0
    idx_max = np.argmax(y_t)
    actual_peak = y_t[idx_max]
    pred_peak = y_p[idx_max]
    return float(100.0 * np.abs(actual_peak - pred_peak) / actual_peak) if actual_peak > 0 else 0.0


def _fit_safe_arima_trajectory(series_vals: np.ndarray, steps: int) -> np.ndarray:
    """Fits ARIMA(1, 1, 0) for `steps` forward steps with linear trend fallback."""
    vals = np.asarray(series_vals, dtype=float)
    if len(vals) < 4:
        last_val = float(vals[-1]) if len(vals) > 0 else 0.0
        return np.full(steps, max(0.0, last_val), dtype=float)

    x_hist = np.arange(len(vals), dtype=float)
    slope, intercept = np.polyfit(x_hist, vals, 1)
    linear_fc = np.maximum(0.0, slope * (len(vals) + np.arange(steps, dtype=float)) + intercept)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(vals, order=(1, 1, 0))
            model_fit = model.fit()
            fc = np.asarray(model_fit.forecast(steps=steps), dtype=float)
            ref_scale = max(1.0, float(np.max(vals)) * 4.0)
            if np.any(~np.isfinite(fc)) or np.any(fc > ref_scale):
                return linear_fc
            return np.maximum(0.0, fc)
    except Exception:
        return linear_fc


def _median_positive_growth(series: pd.Series, default_rate: float = 0.015, low: float = -0.02, high: float = 0.12) -> float:
    """Computes robust median YoY percentage growth excluding zero/missing transitions."""
    vals = pd.to_numeric(series, errors="coerce").dropna().values
    rates = []
    for i in range(1, len(vals)):
        if vals[i - 1] > 0 and vals[i] > 0:
            rates.append((vals[i] - vals[i - 1]) / vals[i - 1])
    if not rates:
        return default_rate
    return float(np.clip(np.median(rates), low, high))


class ForecastingEngine:
    """
    Async live ML forecasting engine (2026-2040) using the two trained .joblib models
    (random_forest_model.joblib + xgboost_model.joblib) blended with runtime ARIMA(1,1,0)
    at fixed ensemble weights (0.45 RF + 0.45 XGBoost + 0.10 ARIMA) purely in RAM.
    """

    def __init__(self, data_path: Optional[str] = None, db_path: Optional[str] = None, db_manager: Optional[DatabaseManager] = None):
        self.data_path = data_path or os.path.join(settings.DATA_PROCESSED_DIR, "processed_data.csv")
        self.db_path = db_path or settings.DB_PATH
        self.db_manager = db_manager or DatabaseManager(self.db_path)
        self.df: Optional[pd.DataFrame] = None

        self.models: Dict[str, Any] = {}
        self.extra_trees_model: Optional[Any] = None
        self.metrics_report: List[Dict[str, Any]] = []
        self.best_model_name: Optional[str] = "Ensemble (0.45 RF + 0.45 XGB + 0.10 ARIMA)"
        self.ensemble_weights = {"RandomForest": 0.45, "XGBoost": 0.45, "ARIMA": 0.10}

        # Exact 17 target-leak-free features expected by random_forest_model.joblib & xgboost_model.joblib
        self.features = [
            'population_total', 'households_total', 'builtup_area_km2',
            'water_connections', 'water_pipeline_length_km',
            'rainfall_mm', 'temperature_avg_c',
            'population_growth_1y', 'builtup_growth_1y', 'connection_growth_1y',
            'demand_lag_1', 'demand_lag_2', 'demand_lag_3',
            'lpcd_lag1', 'demand_per_km2_lag1',
            'demand_per_household_lag1', 'demand_per_connection_lag1'
        ]
        self.target = 'water_demand_mld'
        self.targets = ['water_demand_mld', 'population_total', 'sewer_demand_mld']

        # 17 features for Extra Trees pipeline length model
        self.pipeline_features = PIPELINE_FEATURES
        self.pipeline_targets = PIPELINE_TARGETS

        self.active_pointer_path = os.path.join(settings.MODELS_DIR, "active_model.json")

        self._predict_lock = asyncio.Lock()
        self._model_lock = asyncio.Lock()
        self._validation_lock = asyncio.Lock()
        self._live_cache: Optional[Dict[str, Any]] = None
        self._cache_ttl_seconds: float = 60.0
        self._arima_cache_sig: Optional[Tuple[int, int, float]] = None
        self._arima_trajectories: Dict[int, Dict[str, np.ndarray]] = {}

    def _resolve_active_model_dir(self) -> Optional[str]:
        """Resolves active version folder using mlops.versioning.model_version_manager."""
        return model_version_manager.get_active_model_dir()

    @property
    def rf_path(self) -> str:
        active_dir = self._resolve_active_model_dir()
        if active_dir:
            return os.path.join(active_dir, "random_forest_model.joblib")
        return os.path.join(settings.MODELS_DIR, "random_forest_model.joblib")

    @property
    def xgb_path(self) -> str:
        active_dir = self._resolve_active_model_dir()
        if active_dir:
            return os.path.join(active_dir, "xgboost_model.joblib")
        return os.path.join(settings.MODELS_DIR, "xgboost_model.joblib")

    @property
    def arima_path(self) -> str:
        active_dir = self._resolve_active_model_dir()
        if active_dir:
            return os.path.join(active_dir, "arima_trajectories.joblib")
        return os.path.join(settings.MODELS_DIR, "arima_trajectories.joblib")

    @property
    def extra_trees_path(self) -> str:
        active_dir = self._resolve_active_model_dir()
        if active_dir:
            return os.path.join(active_dir, "extra_trees_pipeline.joblib")
        return os.path.join(settings.MODELS_DIR, "extra_trees_pipeline.joblib")

    def invalidate_cache(self):
        """Clears live in-RAM forecast and ARIMA caches."""
        self._live_cache = None
        self._arima_cache_sig = None
        self._arima_trajectories = {}

    def _ensure_features_sync(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensures the 17 engineered features exist on the historical dataframe."""
        needed = set(self.features + ['water_demand_mld', 'population_total'])
        if not needed.issubset(df.columns):
            from services.data_engine import _engineer_features_sync
            return _engineer_features_sync(df)
        return df.sort_values(by=['ward_no', 'year']).reset_index(drop=True)

    async def _fetch_historical_and_wards(
        self,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None,
        ward_id: Optional[str] = None
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """Fetches base historical data and ward metadata from PostgreSQL (or local processed CSV fallback), with optional 4-tier location hierarchy filtering."""
        hist_rows: List[Dict[str, Any]] = []
        wards: List[Dict[str, Any]] = []
        has_pg = getattr(self.db_manager, "pg_pool", None) is not None
        latest_hist_year = 2025

        if has_pg:
            try:
                latest_hist_year = await self.db_manager.get_latest_available_year()
                async with self.db_manager.get_conn() as conn:
                    # Dynamic WHERE for wards table
                    w_conds = []
                    w_params = []
                    if state:
                        w_params.append(state.strip())
                        w_conds.append(f"LOWER(state) = LOWER(${len(w_params)})")
                    if district:
                        w_params.append(district.strip())
                        w_conds.append(f"LOWER(district) = LOWER(${len(w_params)})")
                    if municipality:
                        w_params.append(municipality.strip())
                        w_conds.append(f"LOWER(municipality) = LOWER(${len(w_params)})")
                    if ward_id and str(ward_id).strip().lower() not in ("all", "allwards", "all_wards", "corporation"):
                        import re
                        digits = re.findall(r'\d+', str(ward_id))
                        w_no = int(digits[0]) if digits else None
                        w_param_idx = len(w_params) + 1
                        w_params.append(str(ward_id).strip())
                        if w_no is not None:
                            w_no_idx = len(w_params) + 1
                            w_params.append(w_no)
                            w_conds.append(f"(LOWER(ward_id) = LOWER(${w_param_idx}) OR ward_no = ${w_no_idx} OR LOWER(ward_name) = LOWER(${w_param_idx}))")
                        else:
                            w_conds.append(f"(LOWER(ward_id) = LOWER(${w_param_idx}) OR LOWER(ward_name) = LOWER(${w_param_idx}))")

                    w_where = ("WHERE " + " AND ".join(w_conds)) if w_conds else ""
                    wards = [
                        dict(w) for w in await conn.fetch(
                            f"SELECT state, district, municipality, ward_no, ward_id, ward_name, ward_area_km2 FROM wards {w_where} ORDER BY ward_no",
                            *w_params
                        )
                    ]

                    # Dynamic WHERE for ward_yearly_data table
                    d_conds = ["year <= $1"]
                    d_params = [latest_hist_year]
                    if state:
                        d_params.append(state.strip())
                        d_conds.append(f"LOWER(state) = LOWER(${len(d_params)})")
                    if district:
                        d_params.append(district.strip())
                        d_conds.append(f"LOWER(district) = LOWER(${len(d_params)})")
                    if municipality:
                        d_params.append(municipality.strip())
                        d_conds.append(f"LOWER(municipality) = LOWER(${len(d_params)})")
                    if ward_id and str(ward_id).strip().lower() not in ("all", "allwards", "all_wards", "corporation"):
                        import re
                        digits = re.findall(r'\d+', str(ward_id))
                        w_no = int(digits[0]) if digits else None
                        d_param_idx = len(d_params) + 1
                        d_params.append(str(ward_id).strip())
                        if w_no is not None:
                            d_no_idx = len(d_params) + 1
                            d_params.append(w_no)
                            d_conds.append(f"(LOWER(ward_id) = LOWER(${d_param_idx}) OR ward_no = ${d_no_idx} OR LOWER(ward_name) = LOWER(${d_param_idx}))")
                        else:
                            d_conds.append(f"(LOWER(ward_id) = LOWER(${d_param_idx}) OR LOWER(ward_name) = LOWER(${d_param_idx}))")

                    d_where = "WHERE " + " AND ".join(d_conds)
                    hist_rows = [
                        dict(r) for r in await conn.fetch(
                            f"""
                            SELECT state, district, municipality, ward_no, ward_id, ward_name, ward_area_km2, year,
                                   population_total, households_total, builtup_area_km2, builtup_percentage,
                                   water_connections, water_pipeline_length_km, sewer_connections,
                                   sewer_pipeline_length_km, rainfall_mm, temperature_avg_c,
                                   water_demand_mld, sewer_demand_mld, pumping_capacity,
                                   water_supply_mld, drainage_length_km
                            FROM ward_yearly_data
                            {d_where}
                            ORDER BY ward_no, year
                            """,
                            *d_params
                        )
                    ]
            except Exception as e:
                logger.warning(f"DB fetch fallback to CSV during historical load: {e}")

        if hist_rows:
            raw_df = pd.DataFrame(hist_rows)
            df = await asyncio.to_thread(self._ensure_features_sync, raw_df)
        else:
            if not os.path.exists(self.data_path):
                from services.data_engine import DataEngine
                engine = DataEngine(db_path=self.db_path, db_manager=self.db_manager)
                await engine.engineer_features()
            csv_df = await asyncio.to_thread(pd.read_csv, self.data_path)
            csv_df = csv_df[csv_df['year'] <= latest_hist_year].copy()
            if state and 'state' in csv_df.columns:
                csv_df = csv_df[csv_df['state'].astype(str).str.strip().str.lower() == state.strip().lower()]
            if district and 'district' in csv_df.columns:
                csv_df = csv_df[csv_df['district'].astype(str).str.strip().str.lower() == district.strip().lower()]
            if municipality and 'municipality' in csv_df.columns:
                csv_df = csv_df[csv_df['municipality'].astype(str).str.strip().str.lower() == municipality.strip().lower()]
            df = await asyncio.to_thread(self._ensure_features_sync, csv_df)

        if not wards and not df.empty:
            for ward_no, grp in df.groupby('ward_no'):
                r0 = grp.iloc[-1]
                wards.append({
                    'ward_no': int(ward_no),
                    'ward_id': str(r0.get('ward_id', f"Ward {int(ward_no)}")),
                    'ward_name': str(r0.get('ward_name', f"Ward {int(ward_no)}")),
                    'municipality': str(r0.get('municipality', 'Unknown')),
                    'zone': str(r0.get('zone', 'Unknown')),
                    'ward_area_km2': float(r0.get('ward_area_km2', 5.0)),
                })

        if not state and not district and not municipality and not ward_id:
            self.df = df
        return df, wards

    async def load_data(self) -> pd.DataFrame:
        """Loads processed historical (<=2025) leak-free data."""
        df, _ = await self._fetch_historical_and_wards()
        return df

    def _run_time_based_validation_sync(self) -> pd.DataFrame:
        """Executes chronological expanding-window validation via ModelValidator."""
        df = self._ensure_features_sync(self.df.copy())
        val_report = model_validator.run_time_based_validation_sync(df, self.features, self.targets)
        if not val_report.empty:
            water_report = val_report[val_report['Target'] == 'water_demand_mld']
            if not water_report.empty:
                errors = {}
                for m in ["XGBoost", "RandomForest", "ARIMA", "Ensemble"]:
                    sub = water_report[water_report['Model'] == m]
                    if not sub.empty:
                        errors[m] = float(sub['sMAPE'].mean())
                if errors:
                    self.best_model_name = min(errors, key=errors.get)
        return val_report

    async def run_time_based_validation(self) -> pd.DataFrame:
        """Executes chronological expanding-window validation off the event loop (single-flight)."""
        async with self._validation_lock:
            if self.df is None:
                await self.load_data()
            return await asyncio.to_thread(self._run_time_based_validation_sync)

    async def save_validation_metrics_to_db(self, val_report: pd.DataFrame):
        """Saves versioned multi-target validation metrics into PostgreSQL model_metrics table."""
        await model_validator.save_validation_metrics_to_db(val_report, self.db_manager, self.df)

    def _train_final_models_sync(self) -> Dict[str, Any]:
        """Trains Multi-Output RandomForest, XGBoost, and Extra Trees on 100% of historical data via ModelTrainer."""
        df = self._ensure_features_sync(self.df.copy())
        result = model_trainer.train_final_models_sync(df, self.features, self.targets)
        self.models = {
            'RandomForest': result['RandomForest'],
            'XGBoost': result['XGBoost'],
            'ExtraTrees': result.get('ExtraTrees')
        }
        self.extra_trees_model = self.models.get('ExtraTrees')
        self.invalidate_cache()
        return self.models

    async def train_final_models(self) -> Dict[str, Any]:
        """Trains Multi-Output RandomForest & XGBoost and persists versioned models."""
        async with self._model_lock:
            if self.df is None:
                await self.load_data()
            return await asyncio.to_thread(self._train_final_models_sync)

    async def _load_models_from_s3_or_disk(self) -> Optional[Dict[str, Any]]:
        """
        Cloud-Native Model Loader:
        1. Checks Supabase PostgreSQL `models` table for active S3 routes.
        2. Streams .joblib models directly from AWS S3 into RAM using io.BytesIO.
        3. If S3 is unreachable or offline, falls back to local disk.
        """
        # Primary Cloud Route: Stream from S3 via Supabase registry
        if storage_service.is_configured:
            try:
                active_rec = None
                conn_mgr = getattr(self.db_manager, "connection", self.db_manager)
                if getattr(conn_mgr, "pg_pool", None) is not None:
                    active_rec = await get_active_model(conn_mgr)

                if active_rec and active_rec.get("rf_route") and active_rec.get("xgb_route"):
                    rf_route = active_rec["rf_route"]
                    xgb_route = active_rec["xgb_route"]
                    logger.info(f"Streaming active model '{active_rec.get('model_name')}' directly from S3 into RAM...")
                    rf_stream = await storage_service.load_model_bytes_from_s3(rf_route)
                    xgb_stream = await storage_service.load_model_bytes_from_s3(xgb_route)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rf = joblib.load(rf_stream)
                        xgb = joblib.load(xgb_stream)

                    # Also load Extra Trees pipeline if available in S3
                    et = None
                    et_route = active_rec.get("extra_trees_route") or f"models/{active_rec.get('model_name')}/extra_trees_pipeline.joblib"
                    try:
                        et_stream = await storage_service.load_model_bytes_from_s3(et_route)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            et = joblib.load(et_stream)
                        logger.info("Successfully loaded Extra Trees pipeline from S3 into memory!")
                    except Exception:
                        pass

                    res = {"RandomForest": rf, "XGBoost": xgb}
                    if et is not None:
                        res["ExtraTrees"] = et
                    logger.info(f"Successfully loaded models ({active_rec.get('m_id')}) from S3 into memory!")
                    return res
            except Exception as e:
                logger.warning(f"Could not load models from S3 ({e}); falling back to local disk.")

        # Secondary Route: Local disk fallback
        return await asyncio.to_thread(self._load_models_from_disk_sync)

    def _load_models_from_disk_sync(self) -> Optional[Dict[str, Any]]:
        """Loads random_forest_model.joblib, xgboost_model.joblib, and extra_trees_pipeline.joblib into RAM."""
        active_dir = self._resolve_active_model_dir()
        if not active_dir:
            return None

        v_rf = os.path.join(active_dir, "random_forest_model.joblib")
        v_xgb = os.path.join(active_dir, "xgboost_model.joblib")
        v_et = os.path.join(active_dir, "extra_trees_pipeline.joblib")
        if not (os.path.exists(v_rf) and os.path.exists(v_xgb)):
            return None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rf = joblib.load(v_rf)
                xgb = joblib.load(v_xgb)
                et = joblib.load(v_et) if os.path.exists(v_et) else None
            res = {"RandomForest": rf, "XGBoost": xgb}
            if et is not None:
                res["ExtraTrees"] = et
            return res
        except Exception as e:
            logger.warning(f"Could not load saved .joblib models cleanly from {active_dir} ({e}); retraining.")
            return None

    async def load_models(self, force_reload: bool = False) -> Dict[str, Any]:
        """Loads models into RAM (from S3 first, disk fallback, retraining last)."""
        async with self._model_lock:
            if not force_reload and "RandomForest" in self.models and "XGBoost" in self.models:
                self.extra_trees_model = self.models.get("ExtraTrees")
                return self.models

            loaded = await self._load_models_from_s3_or_disk()
            if loaded is not None and not force_reload:
                self.models = loaded
                self.extra_trees_model = self.models.get("ExtraTrees")
                logger.info("Loaded active models into RAM.")
                return self.models

            if self.df is None or force_reload:
                await self.load_data()
            return await asyncio.to_thread(self._train_final_models_sync)

    async def _ensure_extra_trees_model(self) -> Any:
        """Ensures the Extra Trees pipeline model is instantiated and loaded into RAM."""
        if self.extra_trees_model is not None:
            return self.extra_trees_model

        await self.load_models()
        if self.extra_trees_model is not None:
            return self.extra_trees_model

        # Check local active dir for extra_trees_pipeline.joblib
        active_dir = self._resolve_active_model_dir()
        if active_dir:
            v_et = os.path.join(active_dir, "extra_trees_pipeline.joblib")
            if os.path.exists(v_et):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self.extra_trees_model = joblib.load(v_et)
                    self.models["ExtraTrees"] = self.extra_trees_model
                    return self.extra_trees_model
                except Exception as e:
                    logger.warning(f"Could not load {v_et}: {e}")

        # Retrain if missing
        logger.info("Extra Trees pipeline not present in loaded models; training now...")
        df = await self.load_data()
        res = await asyncio.to_thread(self._train_final_models_sync)
        self.extra_trees_model = res.get("ExtraTrees")
        return self.extra_trees_model

    def _compute_arima_trajectories_sync(self, df: pd.DataFrame, horizon_years: List[int]) -> Dict[int, Dict[str, np.ndarray]]:
        """Precomputes 15-step ARIMA(1,1,0) trajectories per ward with disk caching and parallel execution."""
        steps = len(horizon_years)
        sig = (
            int(df['year'].max()) if not df.empty else 0,
            len(df),
            round(float(df['water_demand_mld'].sum()), 4) if not df.empty else 0.0,
        )
        if self._arima_cache_sig == sig and self._arima_trajectories:
            return self._arima_trajectories

        # Fast path 1: Check active version folder
        active_dir = self._resolve_active_model_dir()
        arima_load_path = os.path.join(active_dir, "arima_trajectories.joblib") if active_dir else None

        if arima_load_path and os.path.exists(arima_load_path):
            try:
                disk_cache = joblib.load(arima_load_path)
                if isinstance(disk_cache, dict) and disk_cache.get("sig") == sig and "trajectories" in disk_cache:
                    self._arima_cache_sig = sig
                    self._arima_trajectories = disk_cache["trajectories"]
                    logger.info(f"Loaded cached ARIMA trajectories for {len(self._arima_trajectories)} wards from {arima_load_path}.")
                    return self._arima_trajectories
            except Exception as e:
                logger.warning(f"Could not load arima disk cache ({e}); recalculating in parallel.")

        # Sequential calculation (safe from OpenBLAS Windows threading locks)
        trajectories: Dict[int, Dict[str, np.ndarray]] = {}
        for ward_no_val, grp in df.groupby('ward_no'):
            g = grp.sort_values('year')
            wat_vals = pd.to_numeric(g['water_demand_mld'], errors='coerce').fillna(0.0).values
            sew_vals = (
                pd.to_numeric(g['sewer_demand_mld'], errors='coerce').fillna(0.0).values
                if 'sewer_demand_mld' in g.columns
                else wat_vals * settings.SEWAGE_RETURN_FACTOR
            )
            pop_vals = pd.to_numeric(g['population_total'], errors='coerce').fillna(0.0).values
            trajectories[int(ward_no_val)] = {
                "pop": _fit_safe_arima_trajectory(pop_vals, steps),
                "water": _fit_safe_arima_trajectory(wat_vals, steps),
                "sewer": _fit_safe_arima_trajectory(sew_vals, steps),
            }

        self._arima_cache_sig = sig
        self._arima_trajectories = trajectories

        # Save to disk cache only if local directory exists
        if active_dir and os.path.isdir(active_dir):
            try:
                target_arima = os.path.join(active_dir, "arima_trajectories.joblib")
                joblib.dump({"sig": sig, "trajectories": trajectories}, target_arima)
            except Exception:
                pass

        return trajectories

    def _predict_live_batch_sync(
        self,
        df: pd.DataFrame,
        wards: List[Dict[str, Any]],
        horizon_years: Optional[List[int]] = None,
        base_year: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Vectorized batch prediction for all wards across rolling horizon in RAM using the 2 .joblib models
        (random_forest_model.joblib + xgboost_model.joblib) + ARIMA(1,1,0).
        """
        if base_year is None:
            base_year = int(df["year"].max()) if ("year" in df.columns and not df.empty) else 2025
        if horizon_years is None:
            horizon_years = list(range(base_year + 1, base_year + 1 + settings.SIMULATION_HORIZON_YEARS))
        arima_map = self._compute_arima_trajectories_sync(df, horizon_years)
        ward_meta_by_no = {int(w['ward_no']): w for w in wards}

        rf_model = self.models["RandomForest"]
        xgb_model = self.models["XGBoost"]
        w_rf = self.ensemble_weights.get("RandomForest", 0.45)
        w_xgb = self.ensemble_weights.get("XGBoost", 0.45)
        w_arima = self.ensemble_weights.get("ARIMA", 0.10)

        states: List[Dict[str, Any]] = []
        for ward_no, grp in df.groupby('ward_no'):
            w_no = int(ward_no)
            g = grp.sort_values('year')
            last = g.iloc[-1]
            meta = ward_meta_by_no.get(w_no, {})

            wat_hist = list(pd.to_numeric(g['water_demand_mld'], errors='coerce').fillna(0.0).values)
            sew_hist = list(
                pd.to_numeric(g['sewer_demand_mld'], errors='coerce').fillna(0.0).values
                if 'sewer_demand_mld' in g.columns
                else np.asarray(wat_hist) * settings.SEWAGE_RETURN_FACTOR
            )

            ward_area = float(meta.get('ward_area_km2') or last.get('ward_area_km2') or 5.0)
            last_pop = max(1.0, float(last['population_total']))
            last_hh = max(1.0, float(last.get('households_total') or (last_pop / 4.2)))
            last_built = max(0.05, float(last.get('builtup_area_km2') or (ward_area * 0.4)))
            last_w_conn = max(1.0, float(last.get('water_connections') or (last_hh * 0.8)))
            last_w_pipe = max(0.5, float(last.get('water_pipeline_length_km') or 10.0))
            last_s_conn = max(0.0, float(last.get('sewer_connections') or (last_w_conn * 0.6)))
            last_s_pipe = max(0.0, float(last.get('sewer_pipeline_length_km') or (last_w_pipe * 0.7)))

            pop_g = _median_positive_growth(g['population_total'], default_rate=0.018, low=-0.01, high=0.08)
            built_g = _median_positive_growth(g['builtup_area_km2'], default_rate=0.025, low=-0.01, high=0.08)
            conn_g = _median_positive_growth(g['water_connections'], default_rate=0.03, low=-0.01, high=0.10)
            pipe_g = _median_positive_growth(g['water_pipeline_length_km'], default_rate=0.02, low=0.0, high=0.08)
            s_conn_g = _median_positive_growth(g['sewer_connections'], default_rate=conn_g, low=0.0, high=0.12)
            s_pipe_g = _median_positive_growth(g['sewer_pipeline_length_km'], default_rate=pipe_g, low=0.0, high=0.10)

            last_wat = max(0.05, wat_hist[-1])
            last_sew = max(0.04, sew_hist[-1])
            sewer_ratio = float(np.clip(last_sew / last_wat, 0.70, 0.85))

            pumping_cap = float(last.get('pumping_capacity_mld') or last.get('pumping_capacity') or (last_wat * 1.1))
            stp_cap = float(last.get('stp_capacity_mld') or (last_sew * 1.05))
            nrw_pct = float(last.get('non_revenue_water_pct') or 18.0)
            drainage_len = float(last.get('drainage_length_km') or 0.0)
            water_supply = float(last.get('water_supply_mld') or (pumping_cap * 0.8))

            states.append({
                "ward_no": w_no,
                "ward_id": str(meta.get('ward_id') or last.get('ward_id') or f"Ward {w_no}"),
                "ward_name": str(meta.get('ward_name') or last.get('ward_name') or f"Ward {w_no}"),
                "municipality": str(meta.get('municipality') or last.get('municipality') or "Unknown"),
                "zone": str(meta.get('zone') or last.get('zone') or "Unknown"),
                "ward_area_km2": ward_area,
                "wat_hist": wat_hist,
                "sew_hist": sew_hist,
                "sewer_ratio": sewer_ratio,
                "pop": last_pop,
                "hh_ratio": last_hh / last_pop,
                "builtup": last_built,
                "w_conn": last_w_conn,
                "w_pipe": last_w_pipe,
                "s_conn": last_s_conn,
                "s_pipe": last_s_pipe,
                "pop_g": pop_g,
                "built_g": built_g,
                "conn_g": conn_g,
                "pipe_g": pipe_g,
                "s_conn_g": s_conn_g,
                "s_pipe_g": s_pipe_g,
                "drainage_length_km": drainage_len,
                "water_supply_mld": water_supply,
                "rainfall_mm": float(pd.to_numeric(g['rainfall_mm'], errors='coerce').median() if 'rainfall_mm' in g else 950.0),
                "temperature_avg_c": float(pd.to_numeric(g['temperature_avg_c'], errors='coerce').median() if 'temperature_avg_c' in g else 28.5),
                "pumping_cap": pumping_cap,
                "stp_cap": stp_cap,
                "nrw_pct": nrw_pct,
                "arima": arima_map.get(w_no, {}),
            })

        n_wards = len(states)
        if n_wards == 0:
            return []

        results: List[Dict[str, Any]] = []
        for step_idx, year in enumerate(horizon_years):
            # -----------------------------------------------------------------
            # STAGE 1: Cascaded Model-Driven Population Forecasting
            # Predict Year t Population using Multi-Output RF, XGBoost & ARIMA
            # -----------------------------------------------------------------
            pop_feat_rows = []
            prev_pop_arr = np.zeros(n_wards, dtype=float)
            arima_pop_arr = np.zeros(n_wards, dtype=float)
            arima_wat_arr = np.zeros(n_wards, dtype=float)
            arima_sew_arr = np.zeros(n_wards, dtype=float)
            sewer_ratio_arr = np.zeros(n_wards, dtype=float)

            for i, st in enumerate(states):
                prev_pop = st["pop"]
                prev_pop_arr[i] = prev_pop
                arima_pop = float(st["arima"].get("pop", [prev_pop] * len(horizon_years))[step_idx])
                arima_pop_arr[i] = arima_pop

                # Natural annual expansion of urban builtup and physical network lines
                st["builtup"] = min(st["ward_area_km2"] * 0.98, st["builtup"] * (1.0 + st["built_g"]))
                st["w_conn"] = st["w_conn"] * (1.0 + st["conn_g"])
                st["w_pipe"] = st["w_pipe"] * (1.0 + st["pipe_g"])
                st["s_conn"] = st["s_conn"] * (1.0 + st["s_conn_g"])
                st["s_pipe"] = st["s_pipe"] * (1.0 + st["s_pipe_g"])

                d1 = st["wat_hist"][-1]
                d2 = st["wat_hist"][-2] if len(st["wat_hist"]) > 1 else d1
                d3 = st["wat_hist"][-3] if len(st["wat_hist"]) > 2 else d2

                arima_wat_arr[i] = float(st["arima"].get("water", [d1] * len(horizon_years))[step_idx])
                arima_sew_arr[i] = float(st["arima"].get("sewer", [d1 * st["sewer_ratio"]] * len(horizon_years))[step_idx])
                sewer_ratio_arr[i] = st["sewer_ratio"]

                # Prior state feature vector used to predict Year T Population
                pop_feat_rows.append({
                    'population_total': prev_pop,
                    'households_total': prev_pop * st["hh_ratio"],
                    'builtup_area_km2': st["builtup"],
                    'water_connections': st["w_conn"],
                    'water_pipeline_length_km': st["w_pipe"],
                    'rainfall_mm': st["rainfall_mm"],
                    'temperature_avg_c': st["temperature_avg_c"],
                    'population_growth_1y': st["pop_g"],
                    'builtup_growth_1y': st["built_g"],
                    'connection_growth_1y': st["conn_g"],
                    'demand_lag_1': d1,
                    'demand_lag_2': d2,
                    'demand_lag_3': d3,
                    'lpcd_lag1': (d1 * 1_000_000.0) / prev_pop if prev_pop > 0 else settings.CPHEEO_WATER_DEMAND_LPCD,
                    'demand_per_km2_lag1': d1 / st["ward_area_km2"] if st["ward_area_km2"] > 0 else 0.0,
                    'demand_per_household_lag1': (d1 * 1_000_000.0) / (prev_pop * st["hh_ratio"]) if prev_pop > 0 else 0.0,
                    'demand_per_connection_lag1': (d1 * 1_000_000.0) / st["w_conn"] if st["w_conn"] > 0 else 0.0,
                })

            # Inference for Stage 1 Population:
            X_pop = pd.DataFrame(pop_feat_rows)[self.features]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred_rf_stage1 = rf_model.predict(X_pop)
                pred_xgb_stage1 = xgb_model.predict(X_pop)

            if pred_rf_stage1.ndim == 2 and pred_rf_stage1.shape[1] >= 3:
                pred_rf_pop = np.maximum(0.0, pred_rf_stage1[:, 1])
                pred_xgb_pop = np.maximum(0.0, pred_xgb_stage1[:, 1])
                # Cascaded Multi-Model Ensemble for Population:
                pred_pop_arr = w_rf * pred_rf_pop + w_xgb * pred_xgb_pop + w_arima * arima_pop_arr
                # Demographic safety guard: maintain at least 98% of prior year population (prevents negative collapse)
                next_pop_arr = np.maximum(prev_pop_arr * 0.98, pred_pop_arr)
            else:
                # Fallback if legacy single-target model is loaded
                next_pop_arr = np.array([
                    max(1.0, 0.70 * (st["pop"] * (1.0 + st["pop_g"])) + 0.30 * max(st["pop"], arima_pop_arr[i]))
                    for i, st in enumerate(states)
                ])

            # -----------------------------------------------------------------
            # STAGE 2: Dynamic Feature Recalibration with Predicted Population
            # -----------------------------------------------------------------
            wat_feat_rows = []
            next_hh_arr = np.zeros(n_wards, dtype=float)

            for i, st in enumerate(states):
                next_pop = float(next_pop_arr[i])
                prev_pop = float(prev_pop_arr[i])
                st["pop"] = next_pop
                next_hh = next_pop * st["hh_ratio"]
                next_hh_arr[i] = next_hh
                eff_pop_g = (next_pop - prev_pop) / prev_pop if prev_pop > 0 else st["pop_g"]

                d1 = st["wat_hist"][-1]
                d2 = st["wat_hist"][-2] if len(st["wat_hist"]) > 1 else d1
                d3 = st["wat_hist"][-3] if len(st["wat_hist"]) > 2 else d2

                # Recalibrated feature vector with newly predicted population
                wat_feat_rows.append({
                    'population_total': next_pop,
                    'households_total': next_hh,
                    'builtup_area_km2': st["builtup"],
                    'water_connections': st["w_conn"],
                    'water_pipeline_length_km': st["w_pipe"],
                    'rainfall_mm': st["rainfall_mm"],
                    'temperature_avg_c': st["temperature_avg_c"],
                    'population_growth_1y': eff_pop_g,
                    'builtup_growth_1y': st["built_g"],
                    'connection_growth_1y': st["conn_g"],
                    'demand_lag_1': d1,
                    'demand_lag_2': d2,
                    'demand_lag_3': d3,
                    'lpcd_lag1': (d1 * 1_000_000.0) / next_pop if next_pop > 0 else settings.CPHEEO_WATER_DEMAND_LPCD,
                    'demand_per_km2_lag1': d1 / st["ward_area_km2"] if st["ward_area_km2"] > 0 else 0.0,
                    'demand_per_household_lag1': (d1 * 1_000_000.0) / next_hh if next_hh > 0 else 0.0,
                    'demand_per_connection_lag1': (d1 * 1_000_000.0) / st["w_conn"] if st["w_conn"] > 0 else 0.0,
                })

            # -----------------------------------------------------------------
            # STAGE 3: Predict Water Demand and Sewer Load using Recalibrated Features
            # -----------------------------------------------------------------
            X_wat = pd.DataFrame(wat_feat_rows)[self.features]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred_rf_raw = np.maximum(0.0, rf_model.predict(X_wat))
                pred_xgb_raw = np.maximum(0.0, xgb_model.predict(X_wat))

            if pred_rf_raw.ndim == 2 and pred_rf_raw.shape[1] >= 3:
                pred_rf_wat = pred_rf_raw[:, 0]
                pred_rf_sew = pred_rf_raw[:, 2]
                pred_xgb_wat = pred_xgb_raw[:, 0]
                pred_xgb_sew = pred_xgb_raw[:, 2]

                # Multi-output water demand ensemble:
                next_wat_arr = np.maximum(0.0, w_rf * pred_rf_wat + w_xgb * pred_xgb_wat + w_arima * arima_wat_arr)

                # Multi-output sewer flow ensemble:
                ml_sew_pred = w_rf * pred_rf_sew + w_xgb * pred_xgb_sew + w_arima * arima_sew_arr
                raw_sew_arr = 0.85 * ml_sew_pred + 0.15 * arima_sew_arr
                next_sew_arr = np.clip(raw_sew_arr, 0.70 * next_wat_arr, 0.85 * next_wat_arr)
            else:
                pred_rf_wat = pred_rf_raw if pred_rf_raw.ndim == 1 else pred_rf_raw[:, 0]
                pred_xgb_wat = pred_xgb_raw if pred_xgb_raw.ndim == 1 else pred_xgb_raw[:, 0]
                pred_rf_sew = pred_rf_wat * sewer_ratio_arr
                pred_xgb_sew = pred_xgb_wat * sewer_ratio_arr
                next_wat_arr = np.maximum(0.0, w_rf * pred_rf_wat + w_xgb * pred_xgb_wat + w_arima * arima_wat_arr)
                raw_sew_arr = (0.90 * (next_wat_arr * sewer_ratio_arr)) + (0.10 * arima_sew_arr)
                next_sew_arr = np.clip(raw_sew_arr, 0.70 * next_wat_arr, 0.85 * next_wat_arr)

            uncertainty_pct = min(0.35, 0.04 * max(1, year - base_year))
            for i, st in enumerate(states):
                next_pop = float(next_pop_arr[i])
                next_hh = float(next_hh_arr[i])
                next_wat = float(next_wat_arr[i])
                next_sew = float(next_sew_arr[i])
                s_ratio = float(sewer_ratio_arr[i])

                st["wat_hist"].append(next_wat)
                st["sew_hist"].append(next_sew)

                deficit = max(0.0, next_wat - st["pumping_cap"])
                stress_ratio = next_wat / st["pumping_cap"] if st["pumping_cap"] > 0 else 1.5
                net_status = "Red" if stress_ratio >= 1.1 else ("Amber" if stress_ratio >= 0.95 else "Green")
                built_pct = min(98.0, (st["builtup"] / st["ward_area_km2"]) * 100.0) if st["ward_area_km2"] > 0 else 40.0
                sew_cov = min(100.0, (st["s_conn"] / st["w_conn"]) * 100.0) if st["w_conn"] > 0 else 60.0

                results.append({
                    "ward_id": st["ward_id"],
                    "ward_no": st["ward_no"],
                    "ward_name": st["ward_name"],
                    "municipality": st["municipality"],
                    "zone": st["zone"],
                    "ward_area_km2": st["ward_area_km2"],
                    "year": year,
                    "scenario": "Business as Usual",
                    "model_version": "Live_Ensemble_v3.0(0.45RF+0.45XGB+0.10ARIMA)",
                    # Population (projected + ARIMA trend)
                    "population_total": round(next_pop, 1),
                    "households_total": round(next_hh, 1),
                    # Water Demand (2 .joblib models + ARIMA)
                    "water_demand_mld": round(next_wat, 4),
                    "predicted_mld": round(next_wat, 4),
                    "p50": round(next_wat, 4),
                    "p10": round(next_wat * (1.0 - uncertainty_pct), 4),
                    "p25": round(next_wat * (1.0 - 0.5 * uncertainty_pct), 4),
                    "p75": round(next_wat * (1.0 + 0.5 * uncertainty_pct), 4),
                    "p90": round(next_wat * (1.0 + uncertainty_pct), 4),
                    "lower_bound": round(next_wat * (1.0 - uncertainty_pct), 4),
                    "upper_bound": round(next_wat * (1.0 + uncertainty_pct), 4),
                    "rf_mld": round(float(pred_rf_wat[i]), 4),
                    "xgb_mld": round(float(pred_xgb_wat[i]), 4),
                    "arima_mld": round(float(arima_wat_arr[i]), 4),
                    # Sewer Flow (Multi-output ML + ARIMA + CPHEEO bounding)
                    "sewer_demand_mld": round(next_sew, 4),
                    "sewer_flow_mld": round(next_sew, 4),
                    "sewer_lower_bound": round(next_sew * (1.0 - uncertainty_pct), 4),
                    "sewer_upper_bound": round(next_sew * (1.0 + uncertainty_pct), 4),
                    "rf_sewer": round(float(pred_rf_sew[i]), 4),
                    "xgb_sewer": round(float(pred_xgb_sew[i]), 4),
                    "arima_sewer": round(float(arima_sew_arr[i]), 4),
                    # Projected infrastructure & derived utility indicators
                    "builtup_area_km2": round(st["builtup"], 3),
                    "builtup_percentage": round(built_pct, 2),
                    "water_connections": round(st["w_conn"], 1),
                    "water_pipeline_length_km": round(st["w_pipe"], 2),
                    "sewer_connections": round(st["s_conn"], 1),
                    "sewer_pipeline_length_km": round(st["s_pipe"], 2),
                    "sewer_coverage_percentage": round(sew_cov, 2),
                    "pumping_capacity_mld": round(st["pumping_cap"], 4),
                    "water_supply_mld": round(st["water_supply_mld"], 4),
                    "drainage_length_km": round(st["drainage_length_km"], 2),
                    "stp_capacity_mld": round(st["stp_cap"], 4),
                    "non_revenue_water_pct": round(st["nrw_pct"], 2),
                    "per_capita_water_demand_lpcd": round((next_wat * 1_000_000.0) / next_pop, 2) if next_pop > 0 else settings.CPHEEO_WATER_DEMAND_LPCD,
                    "rainfall_mm": round(st["rainfall_mm"], 1),
                    "temperature_avg_c": round(st["temperature_avg_c"], 2),
                    "simulated_population": round(next_pop, 1),
                    "simulated_supply_deficit": round(deficit, 4),
                    "network_status": net_status,
                })

        return results

    async def predict_live(
        self,
        ward_id: Optional[str] = None,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Single-flight cached async entry point returning live ML predictions in RAM
        across the rolling simulation horizon without storing future rows in PostgreSQL.
        """
        try:
            await self.load_models()

            if self.db_manager:
                sim_years = await self.db_manager.get_simulation_years()
                base_year = await self.db_manager.get_latest_available_year()
            else:
                base_year = 2025
                sim_years = list(range(2026, 2026 + settings.SIMULATION_HORIZON_YEARS))

            y_start = int(year_start) if year_start is not None else sim_years[0]
            y_end = int(year_end) if year_end is not None else sim_years[-1]

            now = time.monotonic()
            cached = self._live_cache
            if cached is not None and (now - cached["ts"]) < self._cache_ttl_seconds:
                all_rows = cached["rows"]
            else:
                async with self._predict_lock:
                    now = time.monotonic()
                    cached = self._live_cache
                    if cached is not None and (now - cached["ts"]) < self._cache_ttl_seconds:
                        all_rows = cached["rows"]
                    else:
                        df, wards = await self._fetch_historical_and_wards()
                        all_rows = await asyncio.to_thread(self._predict_live_batch_sync, df, wards, sim_years, base_year)
                        self._live_cache = {"ts": time.monotonic(), "rows": all_rows}

            filtered = [r for r in all_rows if y_start <= r["year"] <= y_end]
            if ward_id and str(ward_id).lower() != "all":
                target_str = str(ward_id).strip().lower()
                filtered = [
                    r for r in filtered
                    if str(r["ward_id"]).lower() == target_str
                    or str(r["ward_no"]) == target_str
                    or target_str in str(r["ward_name"]).lower()
                ]
            return filtered
        except Exception as e:
            logger.error(f"Live ML prediction failed: {e}. Falling back to cached memory state if available.", exc_info=True)
            if self._live_cache and "rows" in self._live_cache:
                fallback_rows = self._live_cache["rows"]
                return [r for r in fallback_rows if (year_start or 2026) <= r.get("year", 0) <= (year_end or 2040)]
            return []

    async def get_ml_baselines_by_ward(self, year_start: Optional[int] = None, year_end: Optional[int] = None) -> Dict[str, Dict[int, Dict[str, float]]]:
        """Extracts live ML baseline demand & population dictionary mapping ward_id -> year -> metrics."""
        if year_start is None or year_end is None:
            if self.db_manager:
                sim_years = await self.db_manager.get_simulation_years()
            else:
                sim_years = list(range(2026, 2041))
            year_start = year_start or sim_years[0]
            year_end = year_end or min(sim_years[0] + 4, sim_years[-1])

        records = await self.predict_live(ward_id="all", year_start=year_start, year_end=year_end)
        baselines: Dict[str, Dict[int, Dict[str, float]]] = {}
        for row in records:
            w_id = str(row['ward_id'])
            yr = int(row['year'])
            baselines.setdefault(w_id, {})[yr] = {
                "water_demand_mld": float(row['water_demand_mld']),
                "sewer_demand_mld": float(row['sewer_demand_mld']),
                "population_total": float(row['population_total']),
            }
        return baselines

    async def get_ml_baseline_for_ward(self, ward_id: str, year_start: Optional[int] = None, year_end: Optional[int] = None) -> Dict[int, Dict[str, float]]:
        """Returns live ML baseline metrics for a specific ward."""
        all_baselines = await self.get_ml_baselines_by_ward(year_start=year_start, year_end=year_end)
        if str(ward_id) in all_baselines:
            return all_baselines[str(ward_id)]
        target_low = str(ward_id).strip().lower()
        for k, v in all_baselines.items():
            if target_low in k.lower():
                return v
        return {}

    async def predict_pipeline_length_live(
        self,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None,
        ward_id: str = "all",
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
        annual_building_growth_pct: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Live predictive pipeline length forecasting for Water & Sewerage infrastructure
        using Extra Trees Regressor wrapped in Pipeline with SimpleImputer.
        Forecasts 17 features dynamically for each year in the horizon.
        """
        et_model = await self._ensure_extra_trees_model()
        if et_model is None:
            raise RuntimeError("Extra Trees pipeline model could not be loaded or trained.")

        sim_years = await self.db_manager.get_simulation_years()
        start = int(year_start) if year_start is not None else sim_years[0]
        end = int(year_end) if year_end is not None else sim_years[-1]
        if start > end:
            start, end = end, start
        horizon_years = list(range(start, end + 1))

        is_all = str(ward_id).strip().lower() in ("all", "allwards", "all_wards", "corporation")
        target_str = str(ward_id).strip().lower()

        df, wards = await self._fetch_historical_and_wards(
            state=state,
            district=district,
            municipality=municipality,
            ward_id=ward_id if not is_all else None
        )
        if df.empty:
            raise RuntimeError(f"No historical data available for state='{state}', district='{district}', municipality='{municipality}', ward_id='{ward_id}'.")

        ward_meta_by_no: Dict[int, Dict[str, Any]] = {}
        for w in wards:
            w_no = int(w.get("ward_no", 0))
            ward_meta_by_no[w_no] = w

        df_pipe = ensure_pipeline_features_sync(df)

        # Build initial ward state from latest historical year
        states: List[Dict[str, Any]] = []
        for ward_no, grp in df_pipe.groupby('ward_no'):
            w_no = int(ward_no)
            g = grp.sort_values('year')
            last = g.iloc[-1]
            meta = ward_meta_by_no.get(w_no, {})

            w_id = str(meta.get('ward_id') or last.get('ward_id') or f"Ward {w_no}")
            w_name = str(meta.get('ward_name') or last.get('ward_name') or f"Ward {w_no}")
            w_muni = str(meta.get('municipality') or last.get('municipality') or "Unknown")
            w_dist = str(meta.get('district') or last.get('district') or "Unknown")
            w_state = str(meta.get('state') or last.get('state') or "Unknown")

            # Strict 4-tier location hierarchy check
            if state and w_state != "Unknown" and w_state.strip().lower() != state.strip().lower():
                continue
            if district and w_dist != "Unknown" and w_dist.strip().lower() != district.strip().lower():
                continue
            if municipality and w_muni != "Unknown" and w_muni.strip().lower() != municipality.strip().lower():
                continue

            if not is_all:
                if (
                    w_id.lower() != target_str
                    and str(w_no) != target_str
                    and target_str not in w_name.lower()
                ):
                    continue

            ward_area = float(meta.get('ward_area_km2') or last.get('ward_area_km2') or 5.0)
            last_pop = max(1.0, float(last['population_total']))
            last_hh = max(1.0, float(last.get('households_total') or (last_pop / 4.2)))
            last_built = max(0.05, float(last.get('builtup_area_km2') or (ward_area * 0.4)))
            last_built_pct = float(last.get('builtup_percentage') or (last_built / ward_area * 100.0))
            last_water_pct = float(last.get('water_percentage') or max(1.0, 100.0 - last_built_pct - 15.0))

            last_w_pipe = max(0.05, float(last.get('water_pipeline_length_km') or 2.0))
            last_s_pipe = max(0.03, float(last.get('sewer_pipeline_length_km') or 1.0))

            # Buildings baseline
            last_b_count = max(1.0, float(last.get('building_count') or (last_hh * 0.92)))
            last_b_res = float(last.get('building_residential_count') or (last_b_count * 0.82))
            last_b_com = float(last.get('building_commercial_count') or (last_b_count * 0.12))
            last_b_inst = float(last.get('building_institutional_count') or (last_b_count * 0.04))
            last_b_ind = float(last.get('building_industrial_count') or (last_b_count * 0.02))
            last_tot_b_area = float(last.get('total_building_area_km2') or (last_built * 0.70))
            last_avg_b_area = float(last.get('average_building_area_km2') or (last_tot_b_area / max(1.0, last_b_count)))
            last_avg_floors = float(last.get('average_floors') or 2.0)

            # Dynamic Compound Growth Formula (CAGR) derived directly from historical data
            first_row = g.iloc[0]
            last_row = g.iloc[-1]
            n_hist_years = max(1, int(last_row['year']) - int(first_row['year']))

            # 1. Historical Population CAGR: ((Pop_end / Pop_start) ^ (1/n)) - 1
            pop_start = max(1.0, float(first_row['population_total']))
            pop_end = max(1.0, float(last_row['population_total']))
            pop_cagr = float(np.clip((pop_end / pop_start) ** (1.0 / n_hist_years) - 1.0, -0.01, 0.08))

            # 2. Historical Built-up Area CAGR: ((Built_end / Built_start) ^ (1/n)) - 1
            built_start = max(0.01, float(first_row.get('builtup_area_km2') or (ward_area * 0.2)))
            built_end = max(0.01, float(last_row.get('builtup_area_km2') or (ward_area * 0.4)))
            built_cagr = float(np.clip((built_end / built_start) ** (1.0 / n_hist_years) - 1.0, -0.01, 0.08))

            # 3. Dynamic Building Compound Growth Rate (CAGR) from historical trend
            first_b = max(1.0, float(first_row.get('building_count') or (float(first_row.get('households_total', 1.0)) * 0.92)))
            last_b = max(1.0, float(last_row.get('building_count') or (float(last_row.get('households_total', 1.0)) * 0.92)))
            b_cagr = float(np.clip((last_b / first_b) ** (1.0 / n_hist_years) - 1.0, 0.005, 0.12))

            # If user provided a what-if percentage, honor it; otherwise use the dynamic compound rate
            b_growth = float(annual_building_growth_pct) / 100.0 if annual_building_growth_pct is not None else b_cagr
            pop_g = pop_cagr
            built_g = built_cagr

            states.append({
                "ward_no": w_no,
                "ward_id": w_id,
                "ward_name": w_name,
                "municipality": w_muni,
                "district": w_dist,
                "state": w_state,
                "ward_area_km2": ward_area,
                "pop": last_pop,
                "hh_ratio": last_hh / last_pop,
                "builtup": last_built,
                "pop_g": pop_g,
                "built_g": built_g,
                "b_growth": b_growth,
                "water_pct": last_water_pct,
                "b_count": last_b_count,
                "b_res": last_b_res,
                "b_com": last_b_com,
                "b_inst": last_b_inst,
                "b_ind": last_b_ind,
                "tot_b_area": last_tot_b_area,
                "avg_b_area": last_avg_b_area,
                "avg_floors": last_avg_floors,
                "water_pipe": last_w_pipe,
                "sewer_pipe": last_s_pipe,
            })

        if not states:
            return []

        results: List[Dict[str, Any]] = []

        for year in horizon_years:
            features_batch: List[Dict[str, Any]] = []

            for st in states:
                # Compound state forward for this year
                st["pop"] = st["pop"] * (1.0 + st["pop_g"])
                st["builtup"] = min(st["ward_area_km2"] * 0.98, st["builtup"] * (1.0 + st["built_g"]))
                built_pct = (st["builtup"] / st["ward_area_km2"]) * 100.0

                # Compound buildings forward
                st["b_count"] = st["b_count"] * (1.0 + st["b_growth"])
                st["b_res"] = st["b_res"] * (1.0 + st["b_growth"])
                st["b_com"] = st["b_com"] * (1.0 + st["b_growth"])
                st["b_inst"] = st["b_inst"] * (1.0 + st["b_growth"])
                st["b_ind"] = st["b_ind"] * (1.0 + st["b_growth"])
                st["tot_b_area"] = st["builtup"] * 0.70
                st["avg_b_area"] = st["tot_b_area"] / max(1.0, st["b_count"])

                pop_density = st["pop"] / st["ward_area_km2"]
                b_density = st["b_count"] / st["ward_area_km2"]
                avg_floors = float(np.clip(1.5 + (pop_density / 5000.0) * 0.5, 1.2, 5.0))
                st["avg_floors"] = avg_floors

                feat_dict = {
                    'year': year,
                    'ward_area_km2': st["ward_area_km2"],
                    'population_total': st["pop"],
                    'households_total': st["pop"] * st["hh_ratio"],
                    'population_density': pop_density,
                    'builtup_area_km2': st["builtup"],
                    'builtup_percentage': built_pct,
                    'water_percentage': st["water_pct"],
                    'building_count': st["b_count"],
                    'building_residential_count': st["b_res"],
                    'building_commercial_count': st["b_com"],
                    'building_institutional_count': st["b_inst"],
                    'building_industrial_count': st["b_ind"],
                    'total_building_area_km2': st["tot_b_area"],
                    'average_building_area_km2': st["avg_b_area"],
                    'average_floors': avg_floors,
                    'building_density': b_density,
                }
                features_batch.append(feat_dict)

            X_df = pd.DataFrame(features_batch)[PIPELINE_FEATURES]
            preds = await asyncio.to_thread(et_model.predict, X_df)

            for i, st in enumerate(states):
                raw_pred_water = float(preds[i][0])
                raw_pred_sewer = float(preds[i][1])

                # Non-shrinkage physical constraint: underground pipelines cannot shrink
                st["water_pipe"] = max(st["water_pipe"], raw_pred_water)
                st["sewer_pipe"] = max(st["sewer_pipe"], raw_pred_sewer)

                results.append({
                    "ward_id": st["ward_id"],
                    "ward_no": st["ward_no"],
                    "ward_name": st["ward_name"],
                    "municipality": st["municipality"],
                    "district": st["district"],
                    "state": st["state"],
                    "year": year,
                    "water_pipeline_length_km": round(st["water_pipe"], 2),
                    "sewer_pipeline_length_km": round(st["sewer_pipe"], 2),
                    "projected_features": {
                        "population_total": int(round(st["pop"])),
                        "builtup_area_km2": round(st["builtup"], 3),
                        "building_count": int(round(st["b_count"])),
                        "building_density": round(st["b_count"] / st["ward_area_km2"], 1),
                        "average_floors": round(st["avg_floors"], 1),
                    }
                })

        return results
