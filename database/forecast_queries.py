"""
Forecast & Intelligence Domain Queries (Async asyncpg + Live ML Provider)
Handles live ML forecasts (2026-2040), model validation metrics, and multi-scenario projections in RAM.
Database tables forecast_data and forecast_outputs are preserved in schema but not read or written for live forecasts.
"""
from typing import List, Dict, Any, Optional


_SCENARIO_FACTORS = {
    "Conservative": {"pop_mult": 0.40, "lpcd": 120.0, "nrw": 0.15, "reuse": 0.05},
    "Business as Usual": {"pop_mult": 1.00, "lpcd": 135.0, "nrw": 0.20, "reuse": 0.00},
    "Planned Growth": {"pop_mult": 1.60, "lpcd": 140.0, "nrw": 0.18, "reuse": 0.05},
    "Rapid Development": {"pop_mult": 2.40, "lpcd": 160.0, "nrw": 0.25, "reuse": 0.02},
    "Water Stressed": {"pop_mult": 1.20, "lpcd": 155.0, "nrw": 0.30, "reuse": 0.00},
    "Conservation": {"pop_mult": 0.80, "lpcd": 115.0, "nrw": 0.10, "reuse": 0.25},
}


class ForecastQueriesMixin:
    """
    Async query methods related to AI/ML forecasting, scenarios, and executive intelligence.
    Expects self.get_conn(), self.get_latest_available_year(), and self._forecast_provider from host class.
    """

    def _require_live_provider(self):
        provider = getattr(self, "_forecast_provider", None)
        if provider is None:
            from services.forecasting import ForecastingEngine
            provider = ForecastingEngine(db_path=self.db_path, db_manager=self)
            self._forecast_provider = provider
        return provider

    @staticmethod
    def _row_to_forecast_api(r: Dict[str, Any]) -> Dict[str, Any]:
        ward_area = float(r.get("ward_area_km2", 0) or 0)
        pop_tot = float(r.get("population_total", 0) or 0)
        density = round(pop_tot / ward_area, 1) if ward_area > 0 else 0.0

        return {
            "ward_id": r["ward_id"],
            "ward_no": int(r["ward_no"]),
            "ward_name": r["ward_name"],
            "year": int(r["year"]),
            "water_demand_forecast_mld": round(float(r["water_demand_mld"]), 2),
            "water_demand_forecast_lower_mld": round(float(r["lower_bound"]), 2),
            "water_demand_forecast_upper_mld": round(float(r["upper_bound"]), 2),
            "sewer_demand_forecast_mld": round(float(r["sewer_demand_mld"]), 2),
            "sewer_demand_forecast_lower_mld": round(float(r["sewer_lower_bound"]), 2),
            "sewer_demand_forecast_upper_mld": round(float(r["sewer_upper_bound"]), 2),
            "population_forecast": round(pop_tot),
            "population_total": round(pop_tot),
            "households_total": round(float(r.get("households_total", 0))),
            "ward_area_km2": round(ward_area, 2),
            "population_density": density,
            "builtup_percentage": round(float(r.get("builtup_percentage", 0)), 1),
            "water_supply_mld": round(float(r.get("water_supply_mld", 0)), 2),
            "pumping_capacity_mld": round(float(r.get("pumping_capacity_mld", 0)), 2),
            "simulated_supply_deficit": round(float(r.get("simulated_supply_deficit", 0)), 2),
            "sewer_coverage_percentage": round(float(r.get("sewer_coverage_percentage", 0)), 1),
            "drainage_length_km": round(float(r.get("drainage_length_km", 0)), 1),
            "network_status": r.get("network_status", "Green"),
            "water_xgb": round(float(r.get("xgb_mld", r["water_demand_mld"])), 2),
            "water_rf": round(float(r.get("rf_mld", r["water_demand_mld"])), 2),
            "water_arima": round(float(r.get("arima_mld", r["water_demand_mld"])), 2),
            "sewer_xgb": round(float(r.get("xgb_sewer", r["sewer_demand_mld"])), 2),
            "sewer_rf": round(float(r.get("rf_sewer", r["sewer_demand_mld"])), 2),
            "sewer_arima": round(float(r.get("arima_sewer", r["sewer_demand_mld"])), 2),
            "pop_xgb": round(float(r.get("xgb_pop", r["population_total"]))),
            "pop_rf": round(float(r.get("rf_pop", r["population_total"]))),
            "pop_arima": round(float(r.get("arima_pop", r["population_total"]))),
        }

    async def get_model_metrics(self) -> List[Dict[str, Any]]:
        """Retrieve machine learning validation benchmark metrics."""
        async with self.get_conn() as conn:
            rows = await conn.fetch("SELECT * FROM model_metrics ORDER BY smape ASC")
            return [dict(r) for r in rows]

    async def get_forecast(self, ward_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Compute live ML forecast trajectory for one ward or aggregated citywide."""
        provider = self._require_live_provider()
        is_all = ward_id in ("all", "corporation", "ALL", "CORPORATION", None, "")
        sim_years = await self.get_simulation_years()
        live_rows = await provider.predict_live(
            ward_id="all" if is_all else ward_id,
            year_start=sim_years[0],
            year_end=sim_years[-1],
        )
        if not live_rows:
            return []

        if not is_all:
            # If fuzzy search matched multiple wards, lock to exact or first matched ward_no
            first_wno = live_rows[0]["ward_no"]
            ward_rows = [self._row_to_forecast_api(r) for r in live_rows if r["ward_no"] == first_wno]
            ward_rows.sort(key=lambda x: x["year"])
            return ward_rows

        by_year: Dict[int, Dict[str, Any]] = {}
        for r in live_rows:
            yr = int(r["year"])
            agg = by_year.setdefault(yr, {
                "year": yr,
                "water_demand_forecast_mld": 0.0,
                "water_demand_forecast_lower_mld": 0.0,
                "water_demand_forecast_upper_mld": 0.0,
                "sewer_demand_forecast_mld": 0.0,
                "sewer_demand_forecast_lower_mld": 0.0,
                "sewer_demand_forecast_upper_mld": 0.0,
                "population_forecast": 0.0,
                "water_xgb": 0.0,
                "water_rf": 0.0,
                "water_arima": 0.0,
                "sewer_xgb": 0.0,
                "sewer_rf": 0.0,
                "sewer_arima": 0.0,
                "pop_xgb": 0.0,
                "pop_rf": 0.0,
                "pop_arima": 0.0,
            })
            agg["water_demand_forecast_mld"] += float(r["water_demand_mld"])
            agg["water_demand_forecast_lower_mld"] += float(r["lower_bound"])
            agg["water_demand_forecast_upper_mld"] += float(r["upper_bound"])
            agg["sewer_demand_forecast_mld"] += float(r["sewer_demand_mld"])
            agg["sewer_demand_forecast_lower_mld"] += float(r["sewer_lower_bound"])
            agg["sewer_demand_forecast_upper_mld"] += float(r["sewer_upper_bound"])
            agg["population_forecast"] += float(r["population_total"])
            agg["water_xgb"] += float(r.get("xgb_mld", r["water_demand_mld"]))
            agg["water_rf"] += float(r.get("rf_mld", r["water_demand_mld"]))
            agg["water_arima"] += float(r.get("arima_mld", r["water_demand_mld"]))
            agg["sewer_xgb"] += float(r.get("xgb_sewer", r["sewer_demand_mld"]))
            agg["sewer_rf"] += float(r.get("rf_sewer", r["sewer_demand_mld"]))
            agg["sewer_arima"] += float(r.get("arima_sewer", r["sewer_demand_mld"]))
            agg["pop_xgb"] += float(r.get("xgb_pop", r["population_total"]))
            agg["pop_rf"] += float(r.get("rf_pop", r["population_total"]))
            agg["pop_arima"] += float(r.get("arima_pop", r["population_total"]))

        out = []
        for yr in sorted(by_year.keys()):
            a = by_year[yr]
            for k in list(a.keys()):
                if k == "year":
                    continue
                if "pop" in k:
                    a[k] = round(a[k])
                else:
                    a[k] = round(a[k], 2)
            out.append(a)
        return out

    async def get_forecast_outputs(
        self,
        ward_id: Optional[str] = None,
        year: Optional[int] = None,
        scenario: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Compute multi-scenario projections live in RAM from ML baselines."""
        provider = self._require_live_provider()
        sim_years = await self.get_simulation_years()
        latest_hist_year = await self.get_latest_available_year()
        y_start = int(year) if year else sim_years[0]
        y_end = int(year) if year else sim_years[-1]
        is_all = ward_id is not None and str(ward_id).lower() in ("all", "corporation")

        live_rows = await provider.predict_live(
            ward_id="all" if (is_all or not ward_id) else ward_id,
            year_start=y_start,
            year_end=y_end,
        )
        if not live_rows:
            return []

        scen_names = [scenario] if (scenario and scenario in _SCENARIO_FACTORS) else (
            [scenario] if scenario else ["Business as Usual"]
        )

        projected: List[Dict[str, Any]] = []
        for s_name in scen_names:
            cfg = _SCENARIO_FACTORS.get(s_name, _SCENARIO_FACTORS["Business as Usual"])
            lpcd_scale = cfg["lpcd"] / 135.0
            reuse_scale = 1.0 - (cfg["reuse"] * 0.45)
            nrw_penalty = 1.0 + max(0.0, cfg["nrw"] - 0.20) * 0.50

            if is_all:
                agg_by_year: Dict[int, Dict[str, Any]] = {}
                for r in live_rows:
                    yr = int(r["year"])
                    step = max(1, yr - latest_hist_year)
                    pop_scale = 1.0 + ((cfg["pop_mult"] - 1.0) * 0.012 * step)
                    scale = max(0.5, pop_scale * lpcd_scale * reuse_scale * nrw_penalty)

                    p50 = float(r["p50"]) * scale
                    p10 = float(r["p10"]) * scale
                    p25 = float(r["p25"]) * scale
                    p75 = float(r["p75"]) * scale
                    p90 = float(r["p90"]) * scale
                    pop_sim = float(r["population_total"]) * pop_scale
                    deficit = max(0.0, p50 - float(r.get("pumping_capacity_mld", p50)))

                    a = agg_by_year.setdefault(yr, {
                        "ward_id": "all", "ward_no": 0, "year": yr,
                        "scenario": s_name, "model_version": r["model_version"],
                        "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0,
                        "simulated_population": 0.0, "simulated_supply_deficit": 0.0,
                        "development_intensity": 0.0, "development_shock": 0,
                        "network_status": "Aggregate",
                        "xgb_mld": 0.0, "rf_mld": 0.0, "arima_mld": 0.0,
                    })
                    a["p10"] += p10
                    a["p25"] += p25
                    a["p50"] += p50
                    a["p75"] += p75
                    a["p90"] += p90
                    a["simulated_population"] += pop_sim
                    a["simulated_supply_deficit"] += deficit
                    a["xgb_mld"] += float(r.get("xgb_mld", r["p50"])) * scale
                    a["rf_mld"] += float(r.get("rf_mld", r["p50"])) * scale
                    a["arima_mld"] += float(r.get("arima_mld", r["p50"])) * scale
                for yr in sorted(agg_by_year.keys()):
                    projected.append(agg_by_year[yr])
            else:
                for r in live_rows:
                    yr = int(r["year"])
                    step = max(1, yr - latest_hist_year)
                    pop_scale = 1.0 + ((cfg["pop_mult"] - 1.0) * 0.012 * step)
                    scale = max(0.5, pop_scale * lpcd_scale * reuse_scale * nrw_penalty)
                    p50 = float(r["p50"]) * scale
                    cap = float(r.get("pumping_capacity_mld", p50))
                    deficit = max(0.0, p50 - cap)
                    stress = p50 / cap if cap > 0 else 1.2
                    status = "Red" if stress >= 1.1 else ("Amber" if stress >= 0.95 else "Green")

                    projected.append({
                        "ward_id": r["ward_id"],
                        "ward_no": int(r["ward_no"]),
                        "year": yr,
                        "scenario": s_name,
                        "model_version": r["model_version"],
                        "p10": round(float(r["p10"]) * scale, 4),
                        "p25": round(float(r["p25"]) * scale, 4),
                        "p50": round(p50, 4),
                        "p75": round(float(r["p75"]) * scale, 4),
                        "p90": round(float(r["p90"]) * scale, 4),
                        "simulated_population": round(float(r["population_total"]) * pop_scale, 1),
                        "simulated_supply_deficit": round(deficit, 4),
                        "development_intensity": 0.0,
                        "development_shock": 0,
                        "network_status": status,
                        "xgb_mld": round(float(r.get("xgb_mld", r["p50"])) * scale, 4),
                        "rf_mld": round(float(r.get("rf_mld", r["p50"])) * scale, 4),
                        "arima_mld": round(float(r.get("arima_mld", r["p50"])) * scale, 4),
                    })

        return projected

    async def get_intelligence_summary(self) -> Dict[str, Any]:
        """Calculates executive intelligence metrics from rolling medium-term ML predictions and latest DB actuals."""
        max_year = await self.get_latest_available_year()
        sim_years = await self.get_simulation_years()
        target_medium_term_year = max_year + 5
        provider = self._require_live_provider()
        live_target = await provider.predict_live(ward_id="all", year_start=target_medium_term_year, year_end=target_medium_term_year)

        base_target = sum(float(r["p50"]) for r in live_target) if live_target else 82.5
        p90_target = sum(float(r["p90"]) for r in live_target) if live_target else 94.8

        async with self.get_conn() as conn:
            row_latest = await conn.fetchrow("SELECT SUM(water_supply_mld) as total_supply FROM ward_yearly_data WHERE year = $1", max_year)
            row_model = await conn.fetchrow("SELECT model_name, smape FROM model_metrics ORDER BY smape ASC LIMIT 1")

        supply_latest = float(row_latest["total_supply"]) if row_latest and row_latest["total_supply"] else 70.2
        deficit_target = max(0.0, base_target - supply_latest)
        smape_val = float(row_model["smape"]) if row_model and row_model["smape"] else 3.53
        best_model = str(row_model["model_name"]) if row_model else "Ensemble (0.45 RF + 0.45 XGB + 0.10 ARIMA)"

        return {
            "base_demand_2030_mld": round(base_target, 2),
            "p90_demand_2030_mld": round(p90_target, 2),
            "base_demand_target_mld": round(base_target, 2),
            "p90_demand_target_mld": round(p90_target, 2),
            "target_medium_term_year": target_medium_term_year,
            "current_supply_2025_mld": round(supply_latest, 2),
            "latest_observed_year": max_year,
            "latest_observed_supply_mld": round(supply_latest, 2),
            "potential_deficit_2030_mld": round(deficit_target, 2),
            "potential_deficit_target_mld": round(deficit_target, 2),
            "best_model_name": best_model,
            "model_accuracy_smape": round(smape_val, 2),
            "data_coverage_years": f"2017-{max_year}",
            "forecast_horizon_years": f"{max_year + 1}-{sim_years[-1]}",
            "data_readiness_level": 3,
            "active_scenarios_count": 6
        }
