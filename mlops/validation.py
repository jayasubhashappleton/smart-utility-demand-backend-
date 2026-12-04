import os
import uuid
import logging
import asyncio
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

from core.config import settings
from mlops.trainer import (
    _fit_safe_arima_trajectory,
    PIPELINE_FEATURES,
    PIPELINE_TARGETS,
    ensure_pipeline_features_sync,
)

logger = logging.getLogger("ModelValidator")


def calculate_smape(y_true, y_pred) -> float:
    """Symmetric Mean Absolute Percentage Error (sMAPE)."""
    y_t = np.array(y_true, dtype=float)
    y_p = np.array(y_pred, dtype=float)
    denominator = (np.abs(y_t) + np.abs(y_p)) / 2.0
    valid_mask = denominator != 0
    if not np.any(valid_mask):
        return 0.0
    diff = np.abs(y_p[valid_mask] - y_t[valid_mask]) / denominator[valid_mask]
    return float(np.mean(diff) * 100.0)


def calculate_underprediction_pct(y_true, y_pred) -> float:
    """Percentage of predictions that underpredict actual demand."""
    y_t = np.array(y_true, dtype=float)
    y_p = np.array(y_pred, dtype=float)
    if len(y_t) == 0:
        return 0.0
    under_count = np.sum(y_p < y_t)
    return float((under_count / len(y_t)) * 100.0)


def calculate_peak_demand_error(y_true, y_pred) -> float:
    """Percentage error on the peak (maximum) observed demand."""
    y_t = np.array(y_true, dtype=float)
    y_p = np.array(y_pred, dtype=float)
    if len(y_t) == 0:
        return 0.0
    peak_idx = int(np.argmax(y_t))
    actual_peak = float(y_t[peak_idx])
    pred_peak = float(y_p[peak_idx])
    if actual_peak == 0:
        return 0.0
    return float(abs(pred_peak - actual_peak) / actual_peak * 100.0)


def _median_positive_growth(
    series: pd.Series,
    default_rate: float = 0.015,
    low: float = -0.02,
    high: float = 0.12
) -> float:
    """Extracts a plausible historical annual growth rate."""
    clean = series.dropna().astype(float)
    if len(clean) < 2:
        return default_rate
    rates = clean.pct_change().dropna()
    bounded = rates[(rates >= low) & (rates <= high)]
    if len(bounded) == 0:
        return default_rate
    med = float(bounded.median())
    return med if np.isfinite(med) else default_rate


class ModelValidator:
    """
    Handles expanding-window chronological cross-validation and database metric persistence.
    """

    def __init__(self):
        self._val_lock = asyncio.Lock()

    def get_baselines_prediction(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Generates predictions for Baseline A (flat), Baseline B (growth), Baseline C (per-capita)."""
        baseline_a, baseline_b, baseline_c = [], [], []
        ward_stats = {}
        for ward, group in train_df.groupby('ward_no'):
            group_sorted = group.sort_values(by='year')
            demand_vals = group_sorted['water_demand_mld'].values
            avg_growth = _median_positive_growth(group_sorted['water_demand_mld'], default_rate=0.02, low=-0.05, high=0.15)
            lpcds = (group_sorted['water_demand_mld'] * 1_000_000) / group_sorted['population_total'].replace(0, np.nan)
            mean_lpcd = lpcds.replace([np.inf, -np.inf], np.nan).dropna().median()
            if pd.isna(mean_lpcd):
                mean_lpcd = settings.CPHEEO_WATER_DEMAND_LPCD
            last_demand = float(demand_vals[-1]) if len(demand_vals) > 0 else 0.0
            ward_stats[ward] = {'avg_growth': avg_growth, 'mean_lpcd': float(mean_lpcd), 'last_demand': last_demand}

        for _, row in val_df.iterrows():
            stats = ward_stats.get(row['ward_no'], {'avg_growth': 0.0, 'mean_lpcd': settings.CPHEEO_WATER_DEMAND_LPCD, 'last_demand': 0.0})
            baseline_a.append(stats['last_demand'])
            baseline_b.append(stats['last_demand'] * (1.0 + stats['avg_growth']))
            baseline_c.append((float(row['population_total']) * stats['mean_lpcd']) / 1_000_000)

        return {
            'Baseline_A': np.array(baseline_a),
            'Baseline_B': np.array(baseline_b),
            'Baseline_C': np.array(baseline_c)
        }

    def get_arima_predictions(self, train_df: pd.DataFrame, val_df: pd.DataFrame, target_col: str = 'water_demand_mld') -> np.ndarray:
        """Generates 1-step ARIMA(1,1,0) predictions per ward for validation."""
        train_by_ward = {
            ward_no: grp.sort_values(by='year')
            for ward_no, grp in train_df.groupby('ward_no', sort=False)
        }
        preds = []
        for ward_no in val_df['ward_no'].tolist():
            ward_train = train_by_ward.get(ward_no)
            vals = (
                ward_train[target_col].values
                if ward_train is not None and target_col in ward_train.columns
                else np.array([0.0])
            )
            preds.append(float(_fit_safe_arima_trajectory(vals, steps=1)[0]))
        return np.array(preds)

    def run_time_based_validation_sync(
        self,
        df: pd.DataFrame,
        features: List[str],
        targets: List[str]
    ) -> pd.DataFrame:
        """
        Executes expanding-window cross-validation across the last historical test years.
        """
        years_available = sorted(df['year'].unique())
        logger.info(f"Historical years available for validation: {years_available}")

        experiments = []
        min_train_years = 3  # Needs at least 3 historical baseline years to compute lag-3 features
        if len(years_available) > min_train_years:
            val_candidate_years = [y for y in years_available[min_train_years:] if any(yr < y for yr in years_available)]
            # Dynamically benchmark up to the 4 most recent available test years
            recent_val_years = val_candidate_years[-4:] if len(val_candidate_years) > 4 else val_candidate_years
            for y in recent_val_years:
                experiments.append({"train_end": y - 1, "val_year": y})
        elif len(years_available) >= 2:
            experiments.append({"train_end": years_available[-2], "val_year": years_available[-1]})

        results_list = []
        for exp in experiments:
            train_end = exp["train_end"]
            val_year = exp["val_year"]

            train_df = df[df['year'] <= train_end]
            val_df = df[df['year'] == val_year]
            if len(val_df) == 0 or len(train_df) == 0:
                continue

            X_train = train_df[features].fillna(0)
            y_train = train_df[targets].fillna(0)
            X_val = val_df[features].fillna(0)
            y_val = val_df[targets].fillna(0).values

            baselines = self.get_baselines_prediction(train_df, val_df)

            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)
            rf.fit(X_train, y_train)
            pred_rf = rf.predict(X_val)

            xgb = MultiOutputRegressor(XGBRegressor(n_estimators=100, random_state=42, learning_rate=0.1, n_jobs=2))
            xgb.fit(X_train, y_train)
            pred_xgb = xgb.predict(X_val)

            pred_arima_cols = [
                self.get_arima_predictions(train_df, val_df, target_col=t)
                for t in targets
            ]
            pred_arima = np.column_stack(pred_arima_cols)
            pred_ens = 0.45 * pred_rf + 0.45 * pred_xgb + 0.10 * pred_arima

            for t_idx, target_name in enumerate(targets):
                y_val_t = y_val[:, t_idx]

                predictions_map = {
                    "RandomForest": pred_rf[:, t_idx],
                    "XGBoost": pred_xgb[:, t_idx],
                    "ARIMA": pred_arima[:, t_idx],
                    "Ensemble": pred_ens[:, t_idx],
                }
                if target_name == "water_demand_mld":
                    predictions_map["Baseline_A"] = baselines["Baseline_A"]
                    predictions_map["Baseline_B"] = baselines["Baseline_B"]
                    predictions_map["Baseline_C"] = baselines["Baseline_C"]

                for model_name, preds in predictions_map.items():
                    preds_c = np.clip(preds, 0, None)
                    results_list.append({
                        "Model": model_name,
                        "Target": target_name,
                        "Val_Year": val_year,
                        "MAE": mean_absolute_error(y_val_t, preds_c),
                        "RMSE": root_mean_squared_error(y_val_t, preds_c),
                        "sMAPE": calculate_smape(y_val_t, preds_c),
                        "Underprediction_%": calculate_underprediction_pct(y_val_t, preds_c),
                        "Peak_Error_%": calculate_peak_demand_error(y_val_t, preds_c),
                        "R2": r2_score(y_val_t, preds_c),
                    })

            # -----------------------------------------------------------------
            # Extra Trees Pipeline Length Cross-Validation (Water & Sewer)
            # -----------------------------------------------------------------
            df_pipe_train = ensure_pipeline_features_sync(train_df)
            df_pipe_val = ensure_pipeline_features_sync(val_df)

            X_pipe_train = df_pipe_train[PIPELINE_FEATURES]
            y_pipe_train = df_pipe_train[PIPELINE_TARGETS].fillna(0.0)
            X_pipe_val = df_pipe_val[PIPELINE_FEATURES]
            y_pipe_val = df_pipe_val[PIPELINE_TARGETS].fillna(0.0).values

            et_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('model', ExtraTreesRegressor(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1
                ))
            ])
            et_pipeline.fit(X_pipe_train, y_pipe_train)
            pred_et = et_pipeline.predict(X_pipe_val)

            for p_idx, p_target in enumerate(PIPELINE_TARGETS):
                y_val_p = y_pipe_val[:, p_idx]
                preds_p = np.clip(pred_et[:, p_idx], 0.0, None)
                results_list.append({
                    "Model": "Extra Trees",
                    "Target": p_target,
                    "Val_Year": val_year,
                    "MAE": float(mean_absolute_error(y_val_p, preds_p)),
                    "RMSE": float(root_mean_squared_error(y_val_p, preds_p)),
                    "sMAPE": float(calculate_smape(y_val_p, preds_p)),
                    "Underprediction_%": float(calculate_underprediction_pct(y_val_p, preds_p)),
                    "Peak_Error_%": float(calculate_peak_demand_error(y_val_p, preds_p)),
                    "R2": float(r2_score(y_val_p, preds_p)),
                })

        val_report = pd.DataFrame(results_list)
        if not val_report.empty:
            water_report = val_report[val_report['Target'] == 'water_demand_mld']
            if not water_report.empty:
                summary = water_report.groupby('Model')[['MAE', 'RMSE', 'sMAPE', 'Underprediction_%', 'Peak_Error_%', 'R2']].mean()
                logger.info(f"\n=== EXPANDING-WINDOW VALIDATION BENCHMARKS ===\n{summary.to_string()}")

        return val_report

    async def save_validation_metrics_to_db(
        self,
        val_report: pd.DataFrame,
        db_manager,
        df: Optional[pd.DataFrame] = None
    ):
        """
        Saves versioned multi-target validation metrics into PostgreSQL model_metrics table.
        Retains historical runs, computes min/max RMSE, and tracks run-over-run accuracy improvement.
        """
        if val_report.empty:
            return

        run_id = f"run_{uuid.uuid4().hex[:8]}"
        years = sorted(df['year'].unique()) if df is not None and 'year' in df else [2017, 2025]
        start_year = int(years[0])
        end_year = int(years[-1])

        def _aggregate_summary(df_in: pd.DataFrame):
            grouped = df_in.groupby(['Model', 'Target']).agg({
                'MAE': 'mean',
                'RMSE': ['mean', 'min', 'max'],
                'sMAPE': 'mean',
                'Underprediction_%': 'mean',
                'Peak_Error_%': 'mean',
                'R2': 'mean',
            }).reset_index()
            flattened = []
            for col in grouped.columns:
                if isinstance(col, tuple):
                    if col[1] == '' or col[1] is None:
                        flattened.append(str(col[0]))
                    else:
                        flattened.append(f"{col[0]}_{col[1]}")
                else:
                    flattened.append(str(col))
            grouped.columns = flattened
            return grouped

        summary = await asyncio.to_thread(_aggregate_summary, val_report)

        rows_to_insert = []
        for _, r in summary.iterrows():
            m_name = str(r['Model']).strip()
            tgt_name = str(r['Target']).strip()
            mae_v = float(r['MAE_mean'])
            rmse_v = float(r['RMSE_mean'])
            min_rmse_v = float(r['RMSE_min'])
            max_rmse_v = float(r['RMSE_max'])
            smape_v = float(r['sMAPE_mean'])
            under_v = float(r['Underprediction_%_mean'])
            peak_v = float(r['Peak_Error_%_mean'])
            r2_v = float(r['R2_mean'])

            rows_to_insert.append({
                "model_name": m_name,
                "target_variable": tgt_name,
                "mae": mae_v,
                "rmse": rmse_v,
                "min_rmse": min_rmse_v,
                "max_rmse": max_rmse_v,
                "smape": smape_v,
                "underprediction_pct": under_v,
                "peak_demand_error": peak_v,
                "r2_score": r2_v,
            })

        try:
            if getattr(db_manager, "pg_pool", None) is not None:
                async with db_manager.get_conn() as conn:
                    # Create or update schema with backward-compatible migrations
                    await conn.execute("""
                    CREATE TABLE IF NOT EXISTS model_metrics (
                        id SERIAL PRIMARY KEY,
                        run_id TEXT,
                        model_name TEXT NOT NULL,
                        target_variable TEXT DEFAULT 'water_demand_mld',
                        validation_period TEXT NOT NULL,
                        start_year INT DEFAULT 2017,
                        end_year INT DEFAULT 2025,
                        mae DOUBLE PRECISION NOT NULL,
                        rmse DOUBLE PRECISION NOT NULL,
                        min_rmse DOUBLE PRECISION,
                        max_rmse DOUBLE PRECISION,
                        smape DOUBLE PRECISION NOT NULL,
                        underprediction_pct DOUBLE PRECISION,
                        peak_demand_error DOUBLE PRECISION,
                        r2_score DOUBLE PRECISION,
                        accuracy_diff_pct DOUBLE PRECISION,
                        status TEXT DEFAULT 'ACTIVE',
                        trained_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                    )
                    """)
                    for col_stmt in [
                        "ALTER TABLE model_metrics DROP CONSTRAINT IF EXISTS model_metrics_model_name_validation_period_key",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS run_id TEXT",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS target_variable TEXT DEFAULT 'water_demand_mld'",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS start_year INT DEFAULT 2017",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS end_year INT DEFAULT 2025",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS min_rmse DOUBLE PRECISION",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS max_rmse DOUBLE PRECISION",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS accuracy_diff_pct DOUBLE PRECISION",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'ACTIVE'",
                        "ALTER TABLE model_metrics ADD COLUMN IF NOT EXISTS trained_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()",
                    ]:
                        try:
                            await conn.execute(col_stmt)
                        except Exception:
                            pass

                    # Compute accuracy diff % against previous ACTIVE run
                    db_insert_tuples = []
                    for item in rows_to_insert:
                        m_name = item["model_name"]
                        t_var = item["target_variable"]
                        cur_rmse = item["rmse"]

                        prev_row = await conn.fetchrow(
                            """
                            SELECT rmse FROM model_metrics
                            WHERE model_name = $1 AND target_variable = $2 AND status = 'ACTIVE'
                            ORDER BY id DESC LIMIT 1
                            """,
                            m_name, t_var
                        )
                        diff_pct = 0.0
                        if prev_row and prev_row["rmse"] and float(prev_row["rmse"]) > 0:
                            p_rmse = float(prev_row["rmse"])
                            diff_pct = round(((p_rmse - cur_rmse) / p_rmse) * 100.0, 2)

                        db_insert_tuples.append((
                            run_id,
                            m_name,
                            t_var,
                            f"Expanding Window {start_year}-{end_year}",
                            start_year,
                            end_year,
                            item["mae"],
                            item["rmse"],
                            item["min_rmse"],
                            item["max_rmse"],
                            item["smape"],
                            item["underprediction_pct"],
                            item["peak_demand_error"],
                            item["r2_score"],
                            diff_pct,
                            "ACTIVE"
                        ))

                    # Archive previous active records
                    await conn.execute("UPDATE model_metrics SET status = 'ARCHIVED' WHERE status = 'ACTIVE'")

                    # Insert new active run records
                    await conn.executemany("""
                    INSERT INTO model_metrics (
                        run_id, model_name, target_variable, validation_period,
                        start_year, end_year, mae, rmse, min_rmse, max_rmse,
                        smape, underprediction_pct, peak_demand_error, r2_score,
                        accuracy_diff_pct, status
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
                    """, db_insert_tuples)

                logger.info(f"Successfully saved {len(db_insert_tuples)} versioned metrics rows to model_metrics (run_id={run_id}).")
            else:
                logger.info("Database pool not active; skipping DB save of validation metrics.")
        except Exception as e:
            logger.warning(f"Could not save validation metrics to DB: {e}")

    async def evaluate_and_save(
        self,
        df: pd.DataFrame,
        features: List[str],
        targets: List[str],
        db_manager
    ) -> pd.DataFrame:
        """
        Async single-flight wrapper to execute validation and persist metrics to DB.
        """
        async with self._val_lock:
            val_report = await asyncio.to_thread(
                self.run_time_based_validation_sync,
                df,
                features,
                targets
            )
            await self.save_validation_metrics_to_db(val_report, db_manager, df)
            return val_report


model_validator = ModelValidator()
