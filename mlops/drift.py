import os
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import scipy.stats as stats

from core.config import settings

logger = logging.getLogger("DriftDetector")


class DriftDetector:
    """
    MLOps Real-Time Data & Concept Drift Detection Service.
    Performs Kolmogorov-Smirnov (KS) two-sample non-parametric drift tests
    comparing reference baseline distributions against incoming or recent operational telemetry.
    """

    CANDIDATE_FEATURES = [
        "water_demand_mld",
        "population_total",
        "builtup_area_km2",
        "water_connections",
        "water_pipeline_length_km",
        "rainfall_mm",
        "temperature_avg_c",
        "sewer_demand_mld"
    ]

    def __init__(self, data_path: Optional[str] = None, db_manager=None):
        self.data_path = data_path or os.path.join(settings.DATA_PROCESSED_DIR, "processed_data.csv")
        self.db_manager = db_manager

    def calculate_drift_report(
        self,
        df: Optional[pd.DataFrame] = None,
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Executes Kolmogorov-Smirnov (KS) two-sample non-parametric drift tests
        across all critical input and target features.
        """
        if df is None or df.empty:
            if os.path.exists(self.data_path):
                df = pd.read_csv(self.data_path)
            else:
                raise ValueError("No telemetry data found in database or processed dataset to evaluate drift.")

        max_year = int(df['year'].max()) if 'year' in df.columns else 2025

        if max_year > 2025:
            baseline_df = df[df['year'] <= 2025]
            current_df = df[df['year'] > 2025]
            baseline_period = "2017-2025 (Historical Baseline)"
            eval_period = f"2026-{max_year} (Uploaded Telemetry)"
        else:
            baseline_df = df[df['year'] <= 2021]
            current_df = df[df['year'] >= 2022]
            baseline_period = "2017-2021 (Historical Baseline)"
            eval_period = "2022-2025 (Recent Telemetry)"

        features_report: Dict[str, Any] = {}
        drift_count = 0

        for feat in self.CANDIDATE_FEATURES:
            if feat in baseline_df.columns and feat in current_df.columns:
                b_vals = pd.to_numeric(baseline_df[feat], errors='coerce').dropna().values
                c_vals = pd.to_numeric(current_df[feat], errors='coerce').dropna().values

                if len(b_vals) > 0 and len(c_vals) > 0:
                    ks_res = stats.ks_2samp(b_vals, c_vals)
                    stat = round(float(ks_res.statistic), 4)
                    p_val = round(float(ks_res.pvalue), 4)
                    has_drift = bool(p_val < alpha)
                    if has_drift:
                        drift_count += 1

                    features_report[feat] = {
                        "feature_name": feat,
                        "ks_statistic": stat,
                        "p_value": p_val,
                        "drift_detected": has_drift,
                        "drift_status": "DRIFT DETECTED" if has_drift else "STABLE",
                        "baseline_mean": round(float(np.mean(b_vals)), 2),
                        "current_mean": round(float(np.mean(c_vals)), 2),
                        "baseline_std": round(float(np.std(b_vals)), 2),
                        "current_std": round(float(np.std(c_vals)), 2)
                    }

        overall_drift = drift_count > 0
        summary = (
            f"Statistical drift detected in {drift_count} of {len(features_report)} utility indicators (significance threshold p < {alpha})."
            if overall_drift else
            f"All {len(features_report)} utility features are stable. No statistically significant distribution drift detected (p >= {alpha})."
        )

        return {
            "status": "SUCCESS",
            "drift_detected": overall_drift,
            "total_features_evaluated": len(features_report),
            "drifted_features_count": drift_count,
            "significance_threshold_p": alpha,
            "baseline_period": baseline_period,
            "evaluation_period": eval_period,
            "total_baseline_samples": len(baseline_df),
            "total_current_samples": len(current_df),
            "features": features_report,
            "summary": summary
        }


drift_detector = DriftDetector()
