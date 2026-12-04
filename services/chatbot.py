import os
import re
import json
import asyncio
import logging
import uuid
import aiofiles
import httpx
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from core.config import settings
from database.db_manager import DatabaseManager
from database.model_queries import get_active_model
from services.system_dynamics import SystemDynamicsEngine
from services.forecasting import ForecastingEngine
from services.recommendations import RecommendationEngine
from mlops.drift import drift_detector
from schemas.chat_models import (
    ChatRequest, ChatResponse, ChatMessage, ChatSource, NavTarget, ChatContext
)

logger = logging.getLogger("GeoUtilityAPI.CivicAI")


class ApplicationKnowledgeBase:
    """
    RAG Knowledge Base indexing project documentation section snippets.
    Strictly used for conceptual explanations, engineering definitions, and CPHEEO formulas.
    """
    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.documents: List[Dict[str, str]] = []
        self._loaded = False

    async def ensure_loaded(self):
        if not self._loaded:
            await self._load_documentation()
            self._loaded = True

    async def _load_documentation(self):
        doc_files = [
            ("SYSTEM_ARCHITECTURE.md", "System Architecture Overview"),
            ("CALCULATIONS_AND_MODEL_PROOFS.md", "Engineering Methodology & Formulas"),
            ("SD_USAGE_AND_IMPLEMENTATION.md", "Policy Scenario Feedback Dynamics"),
            ("README.md", "MTMC GeoUtilityAI Overview")
        ]
        for filename, title in doc_files:
            file_path = os.path.join(self.root_dir, filename)
            if os.path.exists(file_path):
                try:
                    async with aiofiles.open(file_path, "r", encoding="utf-8") as f:
                        content = await f.read()
                    sections = re.split(r'\n(?=#{2,4}\s)', content)
                    for sec in sections:
                        sec_cleaned = sec.strip()
                        if len(sec_cleaned) > 50:
                            self.documents.append({
                                "file": filename,
                                "title": title,
                                "content": sec_cleaned
                            })
                except Exception as e:
                    logger.warning(f"Could not index documentation file {filename}: {e}")

    def search(self, query: str, max_results: int = 2) -> List[Dict[str, str]]:
        query_words = set(re.findall(r'\w+', query.lower()))
        if not query_words:
            return []

        scored_docs = []
        for doc in self.documents:
            content_lower = doc["content"].lower()
            score = sum(2 if word in doc["file"].lower() else 1 for word in query_words if word in content_lower)
            if score > 0:
                scored_docs.append((score, doc))

        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored_docs[:max_results]]


class MunicipalToolRegistry:
    """
    Live Application Tools executing async database getters, analytical models, and simulation engines.
    Authoritative source for all live municipal numbers and telemetry.
    """
    def __init__(
        self,
        db_manager: DatabaseManager,
        root_dir: str,
        forecasting_engine: Optional[ForecastingEngine] = None,
        sd_engine: Optional[SystemDynamicsEngine] = None,
        rec_engine: Optional[RecommendationEngine] = None,
        data_engine: Optional[Any] = None,
    ):
        self.db_manager = db_manager
        self.sd_engine = sd_engine or SystemDynamicsEngine(db_path=db_manager.db_path, db_manager=db_manager)
        self.forecasting_engine = forecasting_engine or ForecastingEngine(db_path=db_manager.db_path, db_manager=db_manager)
        self.rec_engine = rec_engine or RecommendationEngine(db_path=db_manager.db_path, db_manager=db_manager)
        self.data_engine = data_engine

    async def get_dashboard_summary(self, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        water_supply, water_demand, sewerage, drainage, alerts, intel = await asyncio.gather(
            self.db_manager.get_water_supply(year),
            self.db_manager.get_water_demand(year),
            self.db_manager.get_sewerage(year),
            self.db_manager.get_drainage(year),
            self.db_manager.get_alerts(year),
            self.db_manager.get_intelligence_summary(),
        )

        ws = round(float(water_supply.get("total_supply_mld") or 0), 2)
        wd = round(float(water_demand.get("total_demand_mld") or 0), 2)
        def_mld = round(float(water_demand.get("net_deficit_mld") or 0), 2)
        sg = round(float(sewerage.get("total_sewerage_generation_mld") or 0), 2)
        stp_cap = round(float(sewerage.get("total_stp_capacity_mld") or 0), 2)
        stp_util = round(float(sewerage.get("stp_utilization_percentage") or 0), 2)

        return {
            "year": year,
            "total_wards": 64,
            "water_supply_mld": ws,
            "water_demand_mld": wd,
            "net_water_deficit_mld": def_mld,
            "critical_water_wards": water_demand.get("critical_wards_count", 0),
            "sewer_generation_mld": sg,
            "stp_capacity_mld": stp_cap,
            "stp_utilization_pct": stp_util,
            "flood_hotspots": drainage.get("flood_prone_hotspots_count", 0),
            "active_alerts_count": len(alerts),
            "intelligence_summary": intel
        }

    async def get_ward_details(self, ward_id: str, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        if ward_id == "INVALID_WARD":
            return {"error": "Ward not found."}
        normalized_id = await self._normalize_ward_id(ward_id)
        if not normalized_id:
            return {"error": f"Ward '{ward_id}' not found."}
        ward_data = await self.db_manager.get_ward_by_id(normalized_id, year)
        if not ward_data:
            return {"error": f"Ward '{ward_id}' not found in database for year {year}."}
        history, forecasts = await asyncio.gather(
            self.db_manager.get_ward_history(normalized_id),
            self.db_manager.get_forecast(normalized_id),
        )
        return {
            "ward_info": ward_data,
            "history_9yr": history,
            "forecast_5yr": forecasts
        }

    async def get_water_balance(self, ward_id: Optional[str] = None, year: Optional[int] = None, municipality: Optional[str] = None) -> Dict[str, Any]:
        if ward_id == "INVALID_WARD":
            return {"error": "Ward not found."}
        demand_data = await self.db_manager.get_water_demand(year)
        if ward_id and ward_id.lower() not in ("all", "corporation", "none"):
            normalized_id = await self._normalize_ward_id(ward_id)
            if not normalized_id:
                return {"error": f"Ward '{ward_id}' not found."}
            ward_data = await self.db_manager.get_ward_by_id(normalized_id, year)
            if ward_data:
                supply = round(float(ward_data.get("water_supply_mld", 0)), 2)
                demand = round(float(ward_data.get("water_demand_mld", 0)), 2)
                deficit = round(max(0.0, demand - supply), 2)
                lpcd = round(float(ward_data.get("lpcd_water_supply", 0)), 1)
                return {
                    "ward_id": normalized_id,
                    "ward_no": ward_data.get("ward_no"),
                    "ward_name": ward_data.get("ward_name"),
                    "year": ward_data.get("year", year),
                    "population": ward_data.get("population_total"),
                    "water_supply_mld": supply,
                    "water_demand_mld": demand,
                    "deficit_mld": deficit,
                    "is_critical": deficit > 0.5,
                    "per_capita_lpcd": lpcd
                }
            return {"error": f"Ward '{ward_id}' not found."}
        return demand_data

    async def get_sewer_status(self, ward_id: Optional[str] = None, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        if ward_id == "INVALID_WARD":
            return {"error": "Ward not found."}
        sewer_data = await self.db_manager.get_sewerage(year)
        if ward_id and ward_id.lower() not in ("all", "corporation", "none"):
            normalized_id = await self._normalize_ward_id(ward_id)
            if not normalized_id:
                return {"error": f"Ward '{ward_id}' not found."}
            ward_data = await self.db_manager.get_ward_by_id(normalized_id, year)
            if ward_data:
                dem = round(float(ward_data.get("sewer_demand_mld", 0)), 2)
                cov = round(float(ward_data.get("sewer_coverage_percentage", 0)), 1)
                return {
                    "ward_id": normalized_id,
                    "ward_no": ward_data.get("ward_no"),
                    "ward_name": ward_data.get("ward_name"),
                    "year": ward_data.get("year", year),
                    "sewer_demand_mld": dem,
                    "sewer_coverage_pct": cov,
                    "ugd_connected_households": ward_data.get("ugd_connections_total")
                }
            return {"error": f"Ward '{ward_id}' not found."}
        return sewer_data

    async def get_forecast(self, ward_id: Optional[str] = None, metric: str = "water") -> Dict[str, Any]:
        if ward_id == "INVALID_WARD":
            return {"error": "Ward not found."}
        norm_id = (await self._normalize_ward_id(ward_id)) if ward_id and ward_id.lower() not in ("all", "corporation") else "all"
        if ward_id and ward_id.lower() not in ("all", "corporation") and not norm_id:
            return {"error": f"Ward '{ward_id}' not found."}
        forecasts, metrics = await asyncio.gather(
            self.db_manager.get_forecast(norm_id or "all"),
            self.db_manager.get_model_metrics(),
        )
        return {
            "target": norm_id or "Corporation",
            "metric": metric,
            "forecasts_2026_2030": forecasts,
            "forecasts": forecasts,
            "model_validation_metrics": metrics
        }

    async def get_infrastructure_gaps(self, year: Optional[int] = None, municipality: Optional[str] = None) -> List[Dict[str, Any]]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        return await self.db_manager.get_infrastructure_gaps(year=year, municipality=municipality)

    async def get_civic_alerts(self, year: Optional[int] = None) -> List[Dict[str, Any]]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        return await self.db_manager.get_alerts(year=year)

    async def get_flood_risk(self, ward_id: Optional[str] = None, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        if ward_id == "INVALID_WARD":
            return {"error": "Ward not found."}
        drainage, weather = await asyncio.gather(
            self.db_manager.get_drainage(year),
            self.db_manager.get_weather(year),
        )
        if ward_id and ward_id.lower() not in ("all", "corporation", "none"):
            norm_id = await self._normalize_ward_id(ward_id)
            if not norm_id:
                return {"error": f"Ward '{ward_id}' not found."}
            ward_data = await self.db_manager.get_ward_by_id(norm_id, year)
            if ward_data:
                drainage_density = round(float(ward_data.get("drainage_density_km_km2", 2.5)), 2)
                risk_level = "CRITICAL" if drainage_density < 2.0 else ("HIGH" if drainage_density < 3.0 else "MODERATE")
                return {
                    "ward_id": norm_id,
                    "ward_no": ward_data.get("ward_no"),
                    "ward_name": ward_data.get("ward_name"),
                    "year": ward_data.get("year", year),
                    "drainage_length_km": round(float(ward_data.get("drainage_length_km", 0)), 1),
                    "drainage_density_km_km2": drainage_density,
                    "risk_level": risk_level,
                    "annual_rainfall_mm": round(float(weather.get("average_annual_rainfall_mm", 950)), 1),
                    "builtup_pct": round(float(ward_data.get("builtup_percentage", 0)), 1)
                }
            return {"error": f"Ward '{ward_id}' not found."}
        return {
            "drainage_summary": drainage,
            "weather_summary": weather
        }

    async def get_urban_growth(self) -> List[Dict[str, Any]]:
        changes = await self.db_manager.get_temporal_changes("2017_to_2025")
        result = []
        for c in changes:
            result.append({
                "ward_id": c["ward_id"],
                "ward_name": c["ward_name"],
                "builtup_growth_km2": round(float(c["builtup_growth_km2"]), 3),
                "builtup_start_pct": round(float(c["start_builtup_pct"]), 1),
                "builtup_end_pct": round(float(c["end_builtup_pct"]), 1),
                "expansion_rate_annual_pct": round((float(c["end_builtup_pct"]) - float(c["start_builtup_pct"])) / 8.0, 2)
            })
        return result

    async def get_recommendations(self, ward_id: Optional[str] = None, scenario: str = "Business as Usual") -> List[Dict[str, Any]]:
        all_recs = await self.rec_engine.generate_recommendations(scenario=scenario)
        if ward_id and ward_id != "INVALID_WARD":
            norm = await self._normalize_ward_id(ward_id)
            if norm:
                filtered = [r for r in all_recs if r.get("ward_id") == norm]
                if filtered:
                    return filtered
        return all_recs[:6]

    async def get_top_deficit_wards(self, limit: int = 5, year: int = 2025) -> List[Dict[str, Any]]:
        ward_rows = await self.db_manager.get_ward_features(year=year)
        results = []
        for w_data in ward_rows:
            supp = float(w_data.get("water_supply_mld") or 0)
            dem = float(w_data.get("water_demand_mld") or 0)
            def_val = max(0.0, dem - supp)
            results.append({
                "ward_id": w_data["ward_id"],
                "ward_no": w_data.get("ward_no"),
                "ward_name": w_data.get("ward_name"),
                "water_supply_mld": round(supp, 2),
                "water_demand_mld": round(dem, 2),
                "deficit_mld": round(def_val, 2),
                "population": w_data.get("population_total", 0)
            })
        results.sort(key=lambda x: x["deficit_mld"], reverse=True)
        return results[:limit]

    async def compare_wards(self, ward_id_1: str, ward_id_2: str, year: int = 2025) -> Dict[str, Any]:
        if ward_id_1 == "INVALID_WARD" or ward_id_2 == "INVALID_WARD":
            return {"error": "Invalid ward specified for comparison."}
        norm1, norm2 = await asyncio.gather(
            self._normalize_ward_id(ward_id_1),
            self._normalize_ward_id(ward_id_2),
        )
        if not norm1 or not norm2:
            return {"error": "One or both wards specified for comparison were not found."}
        w1, w2 = await asyncio.gather(
            self.db_manager.get_ward_by_id(norm1, year),
            self.db_manager.get_ward_by_id(norm2, year),
        )
        return {
            "year": year,
            "ward_1": w1 if w1 else {"ward_id": norm1, "error": "Not found"},
            "ward_2": w2 if w2 else {"ward_id": norm2, "error": "Not found"}
        }

    async def run_planning_scenario(
        self,
        pop_growth_multiplier: float = 1.0,
        lpcd: float = 135.0,
        nrw: float = 20.0,
        water_reuse: float = 0.0,
        ward_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if ward_id == "INVALID_WARD":
            return []
        params = {
            "pop_growth_multiplier": pop_growth_multiplier,
            "lpcd": lpcd,
            "nrw": nrw,
            "water_reuse": water_reuse
        }
        years = await self.db_manager.get_simulation_years()
        if ward_id and ward_id.lower() not in ("all", "corporation", "none"):
            norm_id = await self._normalize_ward_id(ward_id)
            if not norm_id:
                return []
            ml_base = await self.forecasting_engine.get_ml_baseline_for_ward(norm_id)
            outputs = await self.sd_engine.simulate_ward_sd(norm_id, years, params, exogenous_ml_baseline=ml_base)
        else:
            ml_baselines = await self.forecasting_engine.get_ml_baselines_by_ward()
            outputs = await self.sd_engine.run_sd_simulation_for_all_wards(params, exogenous_ml_baselines_by_ward=ml_baselines)

        return [o.model_dump() if hasattr(o, "model_dump") else dict(o) for o in outputs[:10]]

    async def list_wards(self, municipality: Optional[str] = None) -> List[Dict[str, Any]]:
        muni = municipality if municipality and municipality.lower() not in ("none", "all") else None
        wards = await self.db_manager.get_all_wards(municipality=muni)
        return [
            {
                "ward_no": w.get("ward_no"),
                "ward_id": w.get("ward_id"),
                "ward_name": w.get("ward_name"),
                "municipality": "Tadepalli" if int(w.get("ward_no") or 0) <= 32 else "Mangalagiri",
                "ward_area_km2": w.get("ward_area_km2"),
            }
            for w in wards
        ]

    async def get_model_metrics(self) -> Dict[str, Any]:
        metrics = await self.db_manager.get_model_metrics()
        active_model = None
        if getattr(self.db_manager, "pg_pool", None) is not None:
            try:
                active_model = await get_active_model(self.db_manager)
            except Exception as exc:
                logger.warning(f"Could not fetch active model record: {exc}")
        benchmark = self.data_engine.get_accuracy_benchmark() if self.data_engine else None
        return {
            "active_model": active_model,
            "validation_metrics": metrics[:24] if metrics else [],
            "accuracy_benchmark": benchmark,
            "retention_policy": "Retains the latest active model snapshots in S3 and PostgreSQL `models` registry for instant rollback.",
        }

    async def get_pipeline_forecast(
        self,
        ward_id: Optional[str] = None,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
    ) -> Dict[str, Any]:
        is_all = not ward_id or ward_id.strip().lower() in ("all", "allwards", "all_wards", "corporation", "none")
        norm_id = "all"
        if not is_all:
            norm_id = await self._normalize_ward_id(ward_id)
            if not norm_id:
                return {"error": f"Ward '{ward_id}' not found."}

        latest_hist = await self.db_manager.get_latest_available_year()
        sim_years = await self.db_manager.get_simulation_years()
        start_yr = max(latest_hist + 1, int(year_start)) if year_start else (latest_hist + 1)
        max_yr = sim_years[-1] if sim_years else (latest_hist + 15)
        end_yr = min(max_yr, int(year_end)) if year_end else max_yr
        if start_yr > end_yr:
            start_yr, end_yr = latest_hist + 1, max_yr

        rows = await self.forecasting_engine.predict_pipeline_length_live(
            ward_id=norm_id,
            year_start=start_yr,
            year_end=end_yr,
        )
        if is_all:
            yearly_totals: Dict[int, Dict[str, Any]] = {}
            for r in rows:
                yr = int(r.get("year", 0))
                bucket = yearly_totals.setdefault(yr, {"year": yr, "water_pipeline_length_km": 0.0, "sewer_pipeline_length_km": 0.0, "wards_count": 0})
                bucket["water_pipeline_length_km"] += float(r.get("water_pipeline_length_km") or 0.0)
                bucket["sewer_pipeline_length_km"] += float(r.get("sewer_pipeline_length_km") or 0.0)
                bucket["wards_count"] += 1
            summary = [
                {
                    "year": yr,
                    "water_pipeline_length_km": round(v["water_pipeline_length_km"], 2),
                    "sewer_pipeline_length_km": round(v["sewer_pipeline_length_km"], 2),
                    "wards_count": v["wards_count"],
                }
                for yr, v in sorted(yearly_totals.items())
            ]
            return {"target": "All 64 Wards (Corporation Total)", "model": "ExtraTreesRegressor Pipeline", "yearly_totals": summary}

        return {
            "target": norm_id,
            "model": "ExtraTreesRegressor Pipeline",
            "yearly_forecasts": [
                {
                    "year": int(r["year"]),
                    "water_pipeline_length_km": round(float(r.get("water_pipeline_length_km") or 0.0), 2),
                    "sewer_pipeline_length_km": round(float(r.get("sewer_pipeline_length_km") or 0.0), 2),
                }
                for r in sorted(rows, key=lambda x: int(x.get("year", 0)))
            ],
        }

    async def get_drift_report(self) -> Dict[str, Any]:
        df = self.data_engine.df if self.data_engine else None
        return await asyncio.to_thread(drift_detector.calculate_drift_report, df)

    async def get_sewer_high_utilization_wards(self, threshold_pct: float = 80.0, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        rows = await self.db_manager.get_ward_features(year=year)
        flagged = []
        for r in rows:
            hh = float(r.get("households_total") or 0.0)
            sc = float(r.get("sewer_connections") or 0.0)
            cov = min(100.0, (sc / hh) * 100.0) if hh > 0 else 0.0
            if cov >= threshold_pct:
                flagged.append({
                    "ward_id": r.get("ward_id"),
                    "ward_no": r.get("ward_no"),
                    "ward_name": r.get("ward_name"),
                    "sewer_coverage_pct": round(cov, 1),
                    "sewer_demand_mld": round(float(r.get("sewer_demand_mld") or 0.0), 2),
                })
        flagged.sort(key=lambda x: x["sewer_coverage_pct"], reverse=True)
        return {"year": year, "threshold_pct": threshold_pct, "matching_wards_count": len(flagged), "wards": flagged[:20]}

    async def get_weather_summary(self, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        return await self.db_manager.get_weather(year=year)

    async def get_executive_report(self, ward_id: Optional[str] = None, year: Optional[int] = None) -> Dict[str, Any]:
        if year is None:
            year = await self.db_manager.get_latest_available_year()
        if ward_id and ward_id.lower() not in ("all", "corporation", "none"):
            return await self.get_ward_details(ward_id, year)
        summary, gaps, alerts = await asyncio.gather(
            self.get_dashboard_summary(year),
            self.get_infrastructure_gaps(year),
            self.get_civic_alerts(year),
        )
        return {
            "year": year,
            "dashboard_summary": summary,
            "top_infrastructure_gaps": gaps[:5],
            "top_alerts": alerts[:5],
        }

    async def _normalize_ward_id(self, raw_input: Optional[str]) -> Optional[str]:
        all_wards = await self.db_manager.get_all_wards()
        if not all_wards or not raw_input:
            return None

        s = str(raw_input).strip()

        for w in all_wards:
            if w["ward_id"].lower() == s.lower():
                return w["ward_id"]

        digits = re.findall(r'\d+', s)
        if digits:
            num = int(digits[0])
            if 1 <= num <= 64:
                for w in all_wards:
                    if w.get("ward_no") == num:
                        return w["ward_id"]
            else:
                return None

        for w in all_wards:
            w_name = w.get("ward_name", "").lower()
            if s.lower() in w["ward_id"].lower() or (w_name and s.lower() in w_name):
                return w["ward_id"]

        return None


class MunicipalAIOrchestrator:
    """
    CivicAI Unified Orchestrator handling:
    - Google Gemini LLM reasoning with live MTMC Function Calling (when GEMINI_API_KEY is configured)
    - Multi-Turn Conversation Context Resolution
    - Live Tool Dispatching across Supabase PostgreSQL, ML Forecasts, System Dynamics, Drift, and CapEx engines
    - Graceful deterministic fallback when Gemini is unavailable or unconfigured
    """
    def __init__(
        self,
        db_manager: DatabaseManager,
        root_dir: str,
        forecasting_engine: Optional[ForecastingEngine] = None,
        sd_engine: Optional[SystemDynamicsEngine] = None,
        rec_engine: Optional[RecommendationEngine] = None,
        data_engine: Optional[Any] = None,
    ):
        self.db_manager = db_manager
        self.root_dir = root_dir
        self.knowledge_base = ApplicationKnowledgeBase(root_dir)
        self.tools = MunicipalToolRegistry(
            db_manager=db_manager,
            root_dir=root_dir,
            forecasting_engine=forecasting_engine,
            sd_engine=sd_engine,
            rec_engine=rec_engine,
            data_engine=data_engine,
        )

    @staticmethod
    def _gemini_tool_declarations() -> List[Dict[str, Any]]:
        return [
            {
                "name": "get_dashboard_summary",
                "description": "Get corporation-wide KPI summary across all 64 MTMC wards for a given year (water supply, water demand, deficit, sewer generation, STP utilization, flood hotspots, active alerts).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"year": {"type": "INTEGER", "description": "Historical year (2017-2025/2026). Defaults to latest available year."}},
                },
            },
            {
                "name": "list_wards",
                "description": "List administrative wards in MTMC, optionally filtered by municipality ('tadepalli' or 'mangalagiri').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"municipality": {"type": "STRING", "description": "Optional: 'tadepalli', 'mangalagiri', or 'none'."}},
                },
            },
            {
                "name": "get_ward_details",
                "description": "Get detailed demographics, water supply/demand, sewerage, drainage, 9-year history, and 5-year forecast for a specific ward.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Ward number (1-64), ward name, or ward_id (e.g. '7' or 'Ward 7')."},
                        "year": {"type": "INTEGER", "description": "Optional historical year."},
                    },
                    "required": ["ward_id"],
                },
            },
            {
                "name": "get_water_balance",
                "description": "Get water supply, water demand, deficit (MLD), and per-capita LPCD for a specific ward or the entire corporation.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Optional ward number/name, or 'all' for corporation total."},
                        "year": {"type": "INTEGER", "description": "Optional historical year."},
                    },
                },
            },
            {
                "name": "get_top_deficit_wards",
                "description": "Get the wards with the largest water supply deficits (MLD) ranked highest to lowest.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "limit": {"type": "INTEGER", "description": "Number of top wards to return (default 5, max 20)."},
                        "year": {"type": "INTEGER", "description": "Historical year (default 2025)."},
                    },
                },
            },
            {
                "name": "get_sewer_status",
                "description": "Get sewerage generation, STP capacity/utilization, and UGD connection coverage for a ward or the corporation.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Optional ward number/name, or 'all'."},
                        "year": {"type": "INTEGER", "description": "Optional historical year."},
                    },
                },
            },
            {
                "name": "get_sewer_high_utilization_wards",
                "description": "Find wards whose sewer network coverage/utilization meets or exceeds a percentage threshold (e.g. 80%).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "threshold_pct": {"type": "NUMBER", "description": "Percentage threshold (default 80.0)."},
                        "year": {"type": "INTEGER", "description": "Optional historical year."},
                    },
                },
            },
            {
                "name": "get_forecast",
                "description": "Get live ML ensemble projections (2026-2040: Random Forest + XGBoost + ARIMA) for population, water demand, and sewer demand.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Ward number/name, or 'all' for corporation."},
                        "metric": {"type": "STRING", "description": "Metric focus such as 'water', 'sewer', or 'population'."},
                    },
                },
            },
            {
                "name": "get_pipeline_forecast",
                "description": "Get live Extra Trees Regressor forecasts (2026-2040) for water pipeline length (km) and sewer pipeline length (km).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Ward number/name, or 'all' for corporation totals."},
                        "year_start": {"type": "INTEGER", "description": "Start forecast year (e.g. 2026)."},
                        "year_end": {"type": "INTEGER", "description": "End forecast year (e.g. 2040)."},
                    },
                },
            },
            {
                "name": "get_flood_risk",
                "description": "Get stormwater drainage length, drainage density (km/km2), flood risk classification, and rainfall summary.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Optional ward number/name, or 'all'."},
                        "year": {"type": "INTEGER", "description": "Optional historical year."},
                    },
                },
            },
            {
                "name": "get_weather_summary",
                "description": "Get historical rainfall and temperature trends for MTMC.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"year": {"type": "INTEGER", "description": "Optional historical year."}},
                },
            },
            {
                "name": "get_urban_growth",
                "description": "Get satellite built-up area expansion and vegetation loss trends (2017-2025) across wards.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "get_infrastructure_gaps",
                "description": "Get automated infrastructure and service gaps with severity, evidence, and estimated cost.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "year": {"type": "INTEGER", "description": "Optional year."},
                        "municipality": {"type": "STRING", "description": "Optional: 'tadepalli', 'mangalagiri', or 'none'."},
                    },
                },
            },
            {
                "name": "get_civic_alerts",
                "description": "Get active civic alerts, critical water deficits, and threshold warnings.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"year": {"type": "INTEGER", "description": "Optional year."}},
                },
            },
            {
                "name": "get_recommendations",
                "description": "Get prioritized SSR-calibrated engineering recommendations and CapEx interventions.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Optional ward number/name."},
                        "scenario": {"type": "STRING", "description": "Scenario label, default 'Business as Usual'."},
                    },
                },
            },
            {
                "name": "compare_wards",
                "description": "Compare two MTMC wards side by side across population, water supply/demand, sewerage, built-up area, and drainage.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id_1": {"type": "STRING", "description": "First ward number or name."},
                        "ward_id_2": {"type": "STRING", "description": "Second ward number or name."},
                        "year": {"type": "INTEGER", "description": "Comparison year (default 2025)."},
                    },
                    "required": ["ward_id_1", "ward_id_2"],
                },
            },
            {
                "name": "run_planning_scenario",
                "description": "Run the 7-stock System Dynamics simulation with policy levers (population growth multiplier, LPCD, NRW %, water reuse %).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "pop_growth_multiplier": {"type": "NUMBER", "description": "Population growth multiplier (e.g. 1.15 for +15%)."},
                        "lpcd": {"type": "NUMBER", "description": "Target per-capita water demand in LPCD (default 135.0)."},
                        "nrw": {"type": "NUMBER", "description": "Non-Revenue Water loss percentage (default 20.0)."},
                        "water_reuse": {"type": "NUMBER", "description": "Treated wastewater reuse percentage (default 0.0)."},
                        "ward_id": {"type": "STRING", "description": "Optional ward number/name or 'all'."},
                    },
                },
            },
            {
                "name": "get_model_metrics",
                "description": "Get ML validation metrics (MAE, RMSE, sMAPE, R2, underprediction, peak error), active model registry info, accuracy benchmarks, and retention policy.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "get_drift_report",
                "description": "Run two-sample Kolmogorov-Smirnov statistical drift detection across utility and climate telemetry features.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "get_executive_report",
                "description": "Compile a combined executive summary report for MTMC or a specific ward with top gaps and alerts.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ward_id": {"type": "STRING", "description": "Optional ward number/name."},
                        "year": {"type": "INTEGER", "description": "Optional year."},
                    },
                },
            },
            {
                "name": "navigate_to_module",
                "description": "Provide a UI button that navigates the user to a specific GeoUtilityAI dashboard module.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "tab": {
                            "type": "STRING",
                            "description": "Module tab ID: 'dashboard', 'ward-intel', 'forecasting', 'pipeline-forecast', 'scenarios', 'utility-balance', 'urban-growth', 'drainage', 'infrastructure-gaps', 'alerts', 'data-manager', 'model-intel', or 'settings'.",
                        },
                        "ward_id": {"type": "STRING", "description": "Optional ward_id to focus."},
                        "label": {"type": "STRING", "description": "Human-readable button label."},
                    },
                    "required": ["tab", "label"],
                },
            },
        ]

    async def _execute_gemini_tool(
        self,
        name: str,
        args: Dict[str, Any],
        context: ChatContext,
    ) -> Tuple[Any, Optional[ChatSource], Optional[NavTarget]]:
        args = args or {}
        default_year = context.selected_year
        default_muni = context.selected_municipality if context.selected_municipality != "none" else None

        if name == "get_dashboard_summary":
            data = await self.tools.get_dashboard_summary(args.get("year") or default_year)
            return data, ChatSource(title="Dashboard Summary", module="PostgreSQL Telemetry", detail=f"Year {data.get('year')}"), None
        if name == "list_wards":
            data = await self.tools.list_wards(args.get("municipality") or default_muni)
            return data, ChatSource(title="Ward Registry", module="PostgreSQL Wards", detail=f"{len(data)} wards"), None
        if name == "get_ward_details":
            w = args.get("ward_id") or context.selected_ward or "Ward 1"
            data = await self.tools.get_ward_details(w, args.get("year") or default_year)
            return data, ChatSource(title=f"Ward Details ({w})", module="Ward Telemetry & Forecasts"), None
        if name == "get_water_balance":
            w = args.get("ward_id") or context.selected_ward
            data = await self.tools.get_water_balance(w, args.get("year") or default_year, default_muni)
            return data, ChatSource(title="Water Balance", module="Utility Telemetry"), None
        if name == "get_top_deficit_wards":
            limit = min(20, max(1, int(args.get("limit") or 5)))
            yr = int(args.get("year") or default_year or 2025)
            data = await self.tools.get_top_deficit_wards(limit=limit, year=yr)
            return data, ChatSource(title=f"Top {limit} Deficit Wards", module="Water Balance Ranking", detail=f"Year {yr}"), None
        if name == "get_sewer_status":
            w = args.get("ward_id") or context.selected_ward
            data = await self.tools.get_sewer_status(w, args.get("year") or default_year)
            return data, ChatSource(title="Sewerage & STP Status", module="Sewerage Telemetry"), None
        if name == "get_sewer_high_utilization_wards":
            thresh = float(args.get("threshold_pct") or 80.0)
            data = await self.tools.get_sewer_high_utilization_wards(thresh, args.get("year") or default_year)
            return data, ChatSource(title="High Sewer Coverage Wards", module="Sewerage Telemetry", detail=f">= {thresh}%"), None
        if name == "get_forecast":
            w = args.get("ward_id") or context.selected_ward
            data = await self.tools.get_forecast(w, args.get("metric") or "water")
            return data, ChatSource(title="ML Demand Forecast", module="RF + XGBoost + ARIMA Ensemble"), None
        if name == "get_pipeline_forecast":
            w = args.get("ward_id") or context.selected_ward
            data = await self.tools.get_pipeline_forecast(w, args.get("year_start"), args.get("year_end"))
            return data, ChatSource(title="Pipeline Length Forecast", module="ExtraTreesRegressor Pipeline"), None
        if name == "get_flood_risk":
            w = args.get("ward_id") or context.selected_ward
            data = await self.tools.get_flood_risk(w, args.get("year") or default_year)
            return data, ChatSource(title="Flood Risk & Drainage", module="Stormwater Telemetry"), None
        if name == "get_weather_summary":
            data = await self.tools.get_weather_summary(args.get("year") or default_year)
            return data, ChatSource(title="Weather & Rainfall", module="Climate Telemetry"), None
        if name == "get_urban_growth":
            data = await self.tools.get_urban_growth()
            return data[:25], ChatSource(title="Urban Growth (2017–2025)", module="GeoAI Land Cover"), None
        if name == "get_infrastructure_gaps":
            data = await self.tools.get_infrastructure_gaps(args.get("year") or default_year, args.get("municipality") or default_muni)
            return data[:20], ChatSource(title="Infrastructure Gaps", module="Gap Assessment Engine"), None
        if name == "get_civic_alerts":
            data = await self.tools.get_civic_alerts(args.get("year") or default_year)
            return data[:20], ChatSource(title="Civic Alerts", module="Threshold Monitoring"), None
        if name == "get_recommendations":
            w = args.get("ward_id") or context.selected_ward
            data = await self.tools.get_recommendations(w, args.get("scenario") or "Business as Usual")
            return data[:15], ChatSource(title="CapEx Recommendations", module="Analytical Rules Engine"), None
        if name == "compare_wards":
            data = await self.tools.compare_wards(
                str(args.get("ward_id_1", "1")),
                str(args.get("ward_id_2", "2")),
                int(args.get("year") or default_year or 2025),
            )
            return data, ChatSource(title="Ward Comparison", module="Ward Telemetry"), None
        if name == "run_planning_scenario":
            data = await self.tools.run_planning_scenario(
                pop_growth_multiplier=float(args.get("pop_growth_multiplier") or 1.0),
                lpcd=float(args.get("lpcd") or 135.0),
                nrw=float(args.get("nrw") or 20.0),
                water_reuse=float(args.get("water_reuse") or 0.0),
                ward_id=args.get("ward_id") or context.selected_ward,
            )
            return data, ChatSource(title="System Dynamics Simulation", module="7-Stock SD Engine"), None
        if name == "get_model_metrics":
            data = await self.tools.get_model_metrics()
            return data, ChatSource(title="ML Model Metrics & Registry", module="MLOps Validation & Registry"), None
        if name == "get_drift_report":
            data = await self.tools.get_drift_report()
            return data, ChatSource(title="Statistical Drift Report", module="KS-Test Drift Detector"), None
        if name == "get_executive_report":
            data = await self.tools.get_executive_report(args.get("ward_id") or context.selected_ward, args.get("year") or default_year)
            return data, ChatSource(title="Executive Report", module="MTMC Reporting Engine"), None
        if name == "navigate_to_module":
            nav = NavTarget(
                tab=str(args.get("tab") or "dashboard"),
                ward_id=args.get("ward_id"),
                label=str(args.get("label") or "Open Module"),
            )
            return {"status": "navigation_button_attached", "tab": nav.tab, "label": nav.label}, None, nav

        return {"error": f"Unknown tool '{name}'"}, None, None

    async def _process_with_gemini(self, request: ChatRequest, session_id: str) -> Optional[ChatResponse]:
        api_key = (settings.GEMINI_API_KEY or "").strip()
        if not api_key:
            return None

        model_name = (settings.GEMINI_MODEL or "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        context = request.context or ChatContext()
        prompt = request.message.strip()

        system_instruction = (
            "You are CivicAI, the intelligent AI assistant inside the GeoUtilityAI Smart Civic Utilities platform "
            "for the Mangalagiri–Tadepalli Municipal Corporation (MTMC), covering 64 administrative wards "
            "(Tadepalli: Wards 1–32; Mangalagiri: Wards 33–64).\n\n"
            "Capabilities & Rules:\n"
            "1. You can answer ANY question the user asks — both MTMC smart-city / municipal / civil engineering / "
            "MLOps questions AND general knowledge, math, coding, writing, or conceptual questions.\n"
            "2. Whenever the user asks about live MTMC data, ward metrics, water supply/demand/deficits, sewerage/STP, "
            "drainage/flood risk, weather, demand forecasts (2026–2040), pipeline forecasts, urban growth, infrastructure gaps, "
            "alerts, recommendations, scenarios, ML model metrics/versions, or drift reports, ALWAYS call the provided tools "
            "first and report numbers strictly from tool outputs without fabricating telemetry.\n"
            "3. If a ward or year isn't specified in a municipal follow-up question, use the active UI context or conversation history.\n"
            "4. If the user asks to open or go to a module/page, call `navigate_to_module`.\n"
            "5. Keep answers clear, well-structured, and concise using Markdown (`###` headings, bullet points, `**bold**`, and Markdown tables for comparisons).\n\n"
            f"Active UI Context: current_tab={context.current_tab}, selected_ward={context.selected_ward}, "
            f"selected_year={context.selected_year}, selected_municipality={context.selected_municipality}."
        )

        contents: List[Dict[str, Any]] = []
        for turn in (request.history or [])[-10:]:
            text = (turn.content or "").strip()
            if not text:
                continue
            gemini_role = "model" if turn.role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload_base: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "tools": [{"functionDeclarations": self._gemini_tool_declarations()}],
            "generationConfig": {"temperature": 0.35, "maxOutputTokens": 2048},
        }

        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        tools_called: List[str] = []
        sources: List[ChatSource] = []
        nav_target: Optional[NavTarget] = None

        import routes.deps as deps
        shared_client = getattr(deps, "http_client", None)
        owns_client = shared_client is None or getattr(shared_client, "is_closed", False)
        client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) if owns_client else shared_client

        try:
            for _ in range(4):
                resp = await client.post(url, headers=headers, json={**payload_base, "contents": contents})
                if resp.status_code != 200:
                    logger.warning(f"Gemini API HTTP {resp.status_code}: {resp.text[:300]}")
                    return None

                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    return None

                parts = (candidates[0].get("content") or {}).get("parts") or []
                function_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                text_parts = [p["text"] for p in parts if "text" in p and p.get("text")]

                if not function_calls:
                    final_text = "\n".join(text_parts).strip()
                    if not final_text:
                        return None
                    suggestions = (
                        ["Which wards need attention?", "What are the model validation metrics?", "Show pipeline forecast for 2030"]
                        if tools_called
                        else ["Ask about Ward 7 water balance", "Show ML model metrics", "Which wards have critical deficits?"]
                    )
                    msg = ChatMessage(
                        role="assistant",
                        content=final_text,
                        timestamp=datetime.now().isoformat(),
                        sources=sources or None,
                        nav_target=nav_target,
                        suggested_actions=suggestions,
                    )
                    return ChatResponse(
                        session_id=session_id,
                        message=msg,
                        status="SUCCESS",
                        intent="LLM_TOOL_ASSISTED" if tools_called else "LLM_GENERAL_QA",
                        tool_called=", ".join(tools_called) if tools_called else "gemini",
                    )

                contents.append({"role": "model", "parts": parts})
                tool_execs = await asyncio.gather(
                    *(self._execute_gemini_tool(fc.get("name", ""), fc.get("args") or {}, context) for fc in function_calls),
                    return_exceptions=True,
                )

                fn_response_parts: List[Dict[str, Any]] = []
                for fc, res in zip(function_calls, tool_execs):
                    t_name = fc.get("name", "")
                    tools_called.append(t_name)
                    if isinstance(res, Exception):
                        fn_payload = {"error": str(res)}
                    else:
                        t_data, t_src, t_nav = res
                        if t_src:
                            sources.append(t_src)
                        if t_nav:
                            nav_target = t_nav
                        serialized = json.dumps(t_data, default=str)
                        if len(serialized) > 18000:
                            fn_payload = {"truncated": True, "preview": serialized[:18000]}
                        else:
                            fn_payload = {"result": t_data}
                    fn_response_parts.append({
                        "functionResponse": {
                            "name": t_name,
                            "response": fn_payload,
                        }
                    })
                contents.append({"role": "user", "parts": fn_response_parts})

            return None
        except Exception as exc:
            logger.warning(f"Gemini processing failed, falling back to local engine: {exc}")
            return None
        finally:
            if owns_client:
                await client.aclose()

    async def process_chat(self, request: ChatRequest) -> ChatResponse:
        await self.knowledge_base.ensure_loaded()

        session_id = request.session_id or str(uuid.uuid4())
        prompt = request.message.strip()
        context = request.context or ChatContext()
        history = request.history or []

        # Primary Path: Google Gemini LLM + Live MTMC Function Calling
        llm_response = await self._process_with_gemini(request, session_id)
        if llm_response is not None:
            return llm_response

        # 0. Multi-Turn Context Extraction from Recent Conversation Turns
        history_ward, history_comparison, history_municipality, history_intent, history_scenario_params = await self._extract_conversation_context(history)

        if not context.selected_municipality or context.selected_municipality == "none":
            if history_municipality:
                context.selected_municipality = history_municipality

        # 1. Detect year and ward
        detected_year = self._extract_year(prompt)

        # Boundary validation for out-of-range years
        if detected_year is not None:
            if detected_year < 2017:
                msg = ChatMessage(
                    role="assistant",
                    content=(
                        f"Historical municipal records are available from **2017 to 2025**, "
                        f"and ML demand forecasts run from **2026 to 2040**.\n\n"
                        f"Please specify a year within **2017–2040**."
                    ),
                    timestamp=datetime.now().isoformat(),
                    sources=None,
                    nav_target=None,
                    suggested_actions=[
                        "What was the population in 2017?",
                        "What is the water demand in 2025?",
                        "What is the forecast for 2026?",
                        "Which wards need attention?"
                    ]
                )
                return ChatResponse(
                    session_id=session_id,
                    message=msg,
                    status="SUCCESS",
                    intent="GENERAL_QUERY",
                    tool_called=None
                )
            elif detected_year > 2040:
                msg = ChatMessage(
                    role="assistant",
                    content=(
                        f"Demand forecasts are projected up to **2040**.\n\n"
                        f"Historical records cover **2017–2025**, and ML forecasting models cover **2026–2040**.\n"
                        f"Please specify a year within this horizon."
                    ),
                    timestamp=datetime.now().isoformat(),
                    sources=None,
                    nav_target=None,
                    suggested_actions=[
                        "What is the forecast for 2026?",
                        "What is the forecast for 2030?",
                        "What is the forecast for 2040?",
                        "Which wards need attention?"
                    ]
                )
                return ChatResponse(
                    session_id=session_id,
                    message=msg,
                    status="SUCCESS",
                    intent="GENERAL_QUERY",
                    tool_called=None
                )

        detected_ward = await self._extract_ward(prompt, context, history_ward=history_ward)

        # 2. Extract any scenario parameter overrides from prompt
        scenario_params = self._extract_scenario_params(prompt, history_scenario_params)

        # 3. Detect intent and map to live tool
        detected_intent, tool_name = self._classify_intent(
            prompt, context, history_intent=history_intent, history_comp=history_comparison, detected_year=detected_year
        )

        effective_year = detected_year or context.selected_year or 2025
        context.selected_year = effective_year

        logger.info(f"CivicAI Session {session_id[:8]} | Intent: {detected_intent} | Tool: {tool_name} | Ward: {detected_ward} | Year: {effective_year}")

        # 4. Execute tool data retrieval
        tool_data = None
        nav_target = None

        try:
            if tool_name == "get_dashboard_summary":
                tool_data = await self.tools.get_dashboard_summary(effective_year)
            elif tool_name == "get_ward_details":
                target_w = detected_ward or "Ward 1: Rajarajeswari Nagar"
                tool_data = await self.tools.get_ward_details(target_w, effective_year)
            elif tool_name == "get_water_balance":
                tool_data = await self.tools.get_water_balance(detected_ward, effective_year, context.selected_municipality)
            elif tool_name == "get_top_deficit_wards":
                tool_data = await self.tools.get_top_deficit_wards(limit=5, year=effective_year)
            elif tool_name == "get_sewer_status":
                tool_data = await self.tools.get_sewer_status(detected_ward, effective_year)
            elif tool_name == "get_forecast":
                tool_data = await self.tools.get_forecast(detected_ward, "water")
            elif tool_name == "get_infrastructure_gaps":
                tool_data = await self.tools.get_infrastructure_gaps(effective_year, context.selected_municipality)
            elif tool_name == "get_recommendations":
                tool_data = await self.tools.get_recommendations(detected_ward)
            elif tool_name == "get_civic_alerts":
                tool_data = await self.tools.get_civic_alerts(effective_year)
            elif tool_name == "get_flood_risk":
                tool_data = await self.tools.get_flood_risk(detected_ward, effective_year)
            elif tool_name == "get_urban_growth":
                tool_data = await self.tools.get_urban_growth()
            elif tool_name == "compare_wards":
                comp_pair = await self._extract_comparison_wards(prompt, history_comparison)
                if comp_pair and comp_pair[0] and comp_pair[1]:
                    tool_data = await self.tools.compare_wards(comp_pair[0], comp_pair[1], effective_year)
                else:
                    tool_data = {"error": "Invalid ward specified for comparison"}
            elif tool_name == "run_planning_scenario":
                pop_m = scenario_params.get("pop_growth_multiplier", 1.0)
                lpcd_val = scenario_params.get("lpcd", 135.0)
                nrw_val = scenario_params.get("nrw", 20.0)
                reuse_val = scenario_params.get("water_reuse", 0.0)
                tool_data = await self.tools.run_planning_scenario(
                    pop_growth_multiplier=pop_m,
                    lpcd=lpcd_val,
                    nrw=nrw_val,
                    water_reuse=reuse_val,
                    ward_id=detected_ward
                )

            if detected_intent == "NAVIGATION_QUERY":
                nav_target = self._resolve_navigation_target(prompt, detected_ward)

            rag_snippets = await asyncio.to_thread(self.knowledge_base.search, prompt, max_results=2)

            response_text, suggestions = await self._generate_response(
                prompt=prompt,
                intent=detected_intent,
                context=context,
                tool_data=tool_data,
                rag_snippets=rag_snippets,
                detected_ward=detected_ward,
                nav_target=nav_target,
                scenario_params=scenario_params,
                target_year=detected_year
            )

            message = ChatMessage(
                role="assistant",
                content=response_text,
                timestamp=datetime.now().isoformat(),
                sources=None,
                nav_target=nav_target,
                suggested_actions=suggestions
            )

            return ChatResponse(
                session_id=session_id,
                message=message,
                status="SUCCESS",
                intent=detected_intent,
                tool_called=tool_name
            )
        except Exception as err:
            logger.error(f"CivicAI error processing chat: {err}", exc_info=True)
            fallback_message = ChatMessage(
                role="assistant",
                content="I don't have data for that specific request. Please try asking about the 64 administrative MTMC wards or current municipal metrics.",
                timestamp=datetime.now().isoformat(),
                suggested_actions=[
                    "Which wards need attention?",
                    "Explain the current water situation",
                    "What are the future demand projections?"
                ]
            )
            return ChatResponse(
                session_id=session_id,
                message=fallback_message,
                status="SUCCESS",
                intent=detected_intent,
                tool_called=tool_name
            )

    async def _extract_conversation_context(
        self, history: List[ChatMessage]
    ) -> Tuple[Optional[str], Optional[Tuple[str, str]], Optional[str], Optional[str], Dict[str, float]]:
        last_ward = None
        comparison_wards = None
        last_municipality = None
        last_intent = None
        scenario_params = {}

        recent_history = history[-6:] if history else []
        for msg in reversed(recent_history):
            content = msg.content or ""
            content_lower = content.lower()

            if not last_municipality:
                if "tadepalli" in content_lower:
                    last_municipality = "tadepalli"
                elif "mangalagiri" in content_lower:
                    last_municipality = "mangalagiri"

            if not comparison_wards:
                comp_match = re.findall(r'\b(?:ward\s*(\d{1,2})|WARD_(\d{1,2}))\b', content, re.IGNORECASE)
                if comp_match and len(comp_match) >= 2:
                    w_num1 = comp_match[0][0] or comp_match[0][1]
                    w_num2 = comp_match[1][0] or comp_match[1][1]
                    norm1 = await self.tools._normalize_ward_id(w_num1)
                    norm2 = await self.tools._normalize_ward_id(w_num2)
                    if norm1 and norm2 and norm1 != norm2:
                        comparison_wards = (norm1, norm2)

            if not last_ward:
                m = re.search(r'\b(?:ward|w)\s*[-_]?\s*(\d{1,4})\b', content, re.IGNORECASE)
                if m:
                    val = int(m.group(1))
                    if 1 <= val <= 64:
                        last_ward = await self.tools._normalize_ward_id(str(val))
                else:
                    all_wards = await self.tools.db_manager.get_all_wards()
                    for w in all_wards:
                        w_name = w.get("ward_name", "").lower()
                        if len(w_name) > 3 and w_name in content_lower:
                            last_ward = w["ward_id"]
                            break

        return last_ward, comparison_wards, last_municipality, last_intent, scenario_params

    def _extract_scenario_params(self, prompt: str, history_params: Dict[str, float]) -> Dict[str, float]:
        """Parses what-if scenario parameters (NRW %, LPCD, Population Multiplier, Water Reuse %)."""
        p_lower = prompt.lower()
        params = dict(history_params)

        nrw_match = re.search(r'\bnrw\b[^\d]*(\d{1,2})%?', p_lower)
        if nrw_match:
            params["nrw"] = float(nrw_match.group(1))

        lpcd_match = re.search(r'\b(?:lpcd|consumption)\b[^\d]*(\d{2,3})', p_lower)
        if lpcd_match:
            params["lpcd"] = float(lpcd_match.group(1))

        pop_match = re.search(r'\bpopulation\b[^\d]*(\d{1,2})\s*%', p_lower)
        if pop_match:
            pct = float(pop_match.group(1))
            params["pop_growth_multiplier"] = 1.0 + (pct / 100.0)

        reuse_match = re.search(r'\b(?:reuse|recycling)\b[^\d]*(\d{1,2})%?', p_lower)
        if reuse_match:
            params["water_reuse"] = float(reuse_match.group(1))

        return params

    def _extract_year(self, prompt: str) -> Optional[int]:
        """
        Extracts a 4-digit calendar year (e.g. 2017, 2025, 2028, 2035, 2040) from the user prompt.
        """
        matches = [int(y) for y in re.findall(r'\b(19\d{2}|20\d{2})\b', prompt)]
        return matches[0] if matches else None

    async def _extract_ward(self, prompt: str, context: ChatContext, history_ward: Optional[str] = None) -> Optional[str]:
        p_lower = prompt.lower()

        m_explicit = re.search(r'\b(?:ward|wrad|wrd|w)\s*[-_]?\s*(\d{1,4})\b', prompt, re.IGNORECASE)
        if m_explicit:
            val = int(m_explicit.group(1))
            if val >= 1900:
                pass
            elif val < 1 or val > 64:
                return "INVALID_WARD"
            else:
                norm = await self.tools._normalize_ward_id(str(val))
                if norm:
                    return norm

        if "ward" in p_lower or "wrad" in p_lower or "wrd" in p_lower:
            nums = [n for n in re.findall(r'\b\d{1,4}\b', prompt) if int(n) < 1900]
            if nums:
                val = int(nums[0])
                if val < 1 or val > 64:
                    return "INVALID_WARD"
                norm = await self.tools._normalize_ward_id(str(val))
                if norm:
                    return norm

        all_wards = await self.tools.db_manager.get_all_wards()
        for w in all_wards:
            w_name = w.get("ward_name", "").lower()
            words = [word for word in re.findall(r'\w+', w_name) if len(word) > 3]
            if any(word in p_lower for word in words) or (w_name and w_name in p_lower):
                return w["ward_id"]

        has_pronoun = any(kw in p_lower for kw in ["its", "this ward", "that ward", "the ward", "it", "here", "same for", "what about it", "how about it"])
        if has_pronoun and history_ward:
            return history_ward

        if context.selected_ward:
            norm = await self.tools._normalize_ward_id(context.selected_ward)
            if norm:
                return norm

        if history_ward:
            return history_ward

        return None

    async def _extract_comparison_wards(
        self, prompt: str, history_comp: Optional[Tuple[str, str]] = None
    ) -> Optional[Tuple[str, str]]:
        all_w = await self.tools.db_manager.get_all_wards()
        nums = [n for n in re.findall(r'\b\d{1,4}\b', prompt) if int(n) < 1900]

        if len(nums) >= 2:
            w1 = await self.tools._normalize_ward_id(nums[0])
            w2 = await self.tools._normalize_ward_id(nums[1])
            if w1 and w2 and w1 != w2:
                return (w1, w2)

        found_wards = []
        p_lower = prompt.lower()
        for w in all_w:
            w_name = w.get("ward_name", "").lower()
            if len(w_name) > 3 and w_name in p_lower:
                if w["ward_id"] not in found_wards:
                    found_wards.append(w["ward_id"])
        if len(found_wards) >= 2:
            return (found_wards[0], found_wards[1])

        if history_comp:
            return history_comp

        if len(all_w) >= 7:
            return (all_w[2]["ward_id"], all_w[6]["ward_id"])

        return None

    def _classify_intent(
        self,
        prompt: str,
        context: ChatContext,
        history_intent: Optional[str] = None,
        history_comp: Optional[Tuple[str, str]] = None,
        detected_year: Optional[int] = None
    ) -> Tuple[str, Optional[str]]:
        p = prompt.lower()

        has_municipal_context = (
            bool(re.search(r'\b(?:ward|wrad|wrd|w)\s*[-_]?\s*\d+\b', p))
            or (detected_year is not None)
            or any(kw in p for kw in ["water", "sewer", "drainage", "flood", "demand", "supply", "deficit", "mtmc", "population", "demographic"])
        )

        off_topic_pattern = r'\b(?:python|java|c\+\+|c#|javascript|react|html|css|programming|coding|recipe|cook|joke|story|movie|song|music|game|football|cricket|sports|president|prime minister|capital of|weather in|bitcoin|crypto|chatgpt|openai|gemini|who is elon|physics|chemistry|biology|calculator)\b'
        if not has_municipal_context and re.search(off_topic_pattern, p):
            return "OFF_TOPIC", None

        if bool(re.search(r'\b(?:hi|hello|hey|help)\b', p)) or any(kw in p for kw in ["who are you", "what can you do", "what is this", "civicai"]):
            return "APPLICATION_HELP", None

        if any(kw in p for kw in ["open", "go to", "navigate", "show page", "switch to"]):
            return "NAVIGATION_QUERY", None

        if any(kw in p for kw in ["top 5", "top five", "highest demand", "highest deficit", "worst deficit", "most deficit", "top wards"]):
            return "RANKING_QUERY", "get_top_deficit_wards"

        if any(kw in p for kw in ["recommendation", "recommend", "action", "what should", "priority intervention", "what action"]):
            return "RECOMMENDATION_QUERY", "get_recommendations"

        if any(kw in p for kw in ["which one", "which of these", "higher", "greater", "lower", "better", "worse", "between the two"]) and history_comp:
            return "COMPARISON_QUERY", "compare_wards"

        if any(kw in p for kw in ["compare", "versus", "vs", "difference between ward"]):
            return "COMPARISON_QUERY", "compare_wards"

        if any(kw in p for kw in ["what if", "scenario", "nrw is", "reduced to", "grows by", "reuse is", "simulation"]):
            return "SCENARIO_QUERY", "run_planning_scenario"

        is_future_year = detected_year is not None and (2026 <= detected_year <= 2040)
        if is_future_year or any(kw in p for kw in ["forecast", "projected", "projection", "2026", "2027", "2028", "2029", "2030", "2035", "2040", "future demand", "future"]):
            return "FORECAST_QUERY", "get_forecast"

        if any(kw in p for kw in ["alert", "warning", "critical alert", "notification"]):
            return "CIVIC_ALERT_QUERY", "get_civic_alerts"

        if any(kw in p for kw in ["water deficit", "water demand", "water supply", "mld", "lpcd", "water"]):
            return "WATER_QUERY", "get_water_balance"

        if any(kw in p for kw in ["sewer", "sewerage", "stp", "ugd", "wastewater"]):
            return "SEWER_QUERY", "get_sewer_status"

        if any(kw in p for kw in ["gap", "infrastructure gap", "ssr", "capex", "budget", "underserved", "infrastructure"]):
            return "INFRASTRUCTURE_QUERY", "get_infrastructure_gaps"

        if any(kw in p for kw in ["flood", "drainage", "stormwater", "runoff", "rainfall", "rain", "vulnerable"]):
            return "FLOOD_RISK_QUERY", "get_flood_risk"

        if any(kw in p for kw in ["urban growth", "growth", "builtup", "udii", "satellite", "expansion"]):
            return "URBAN_GROWTH_QUERY", "get_urban_growth"

        if any(kw in p for kw in ["dashboard", "kpi", "summary", "overview", "application"]):
            return "DASHBOARD_QUERY", "get_dashboard_summary"

        if any(kw in p for kw in ["ward", "demographic", "population", "household", "history", "historical", "trend"]):
            return "WARD_QUERY", "get_ward_details"

        core_municipal_terms = [
            "water", "sewer", "sewerage", "stp", "ugd", "drain", "drainage", "flood", "rain", "stormwater",
            "forecast", "projection", "population", "builtup", "growth", "urban", "ward", "infrastructure",
            "gap", "capex", "alert", "warning", "scenario", "simulation", "dashboard", "mtmc", "mangalagiri",
            "tadepalli", "corporation", "mld", "lpcd", "algorithm", "methodology", "arima", "xgboost",
            "system dynamics", "open", "navigate", "attention", "situation", "status", "demand", "supply"
        ]
        has_municipal_term = (
            any(term in p for term in core_municipal_terms)
            or bool(re.search(r'\b(?:ward|wrad|wrd|w)\s*[-_]?\s*\d+\b', p))
            or (detected_year is not None)
        )

        if not has_municipal_term:
            return "OFF_TOPIC", None

        tab = context.current_tab or "dashboard"
        if tab == "ward-intel":
            return "WARD_QUERY", "get_ward_details"
        elif tab in ("utility-balance", "water-supply", "water-demand"):
            return "WATER_QUERY", "get_water_balance"
        elif tab in ("drainage", "flood-risk"):
            return "FLOOD_RISK_QUERY", "get_flood_risk"
        elif tab == "forecasting":
            return "FORECAST_QUERY", "get_forecast"
        elif tab == "scenarios":
            return "SCENARIO_QUERY", "run_planning_scenario"
        elif tab == "infrastructure-gaps":
            return "INFRASTRUCTURE_QUERY", "get_infrastructure_gaps"
        elif tab == "urban-growth":
            return "URBAN_GROWTH_QUERY", "get_urban_growth"
        elif tab == "alerts":
            return "CIVIC_ALERT_QUERY", "get_civic_alerts"

        return "GENERAL_QUERY", "get_dashboard_summary"

    def _resolve_navigation_target(self, prompt: str, ward_id: Optional[str]) -> NavTarget:
        p = prompt.lower()
        target_ward = ward_id if ward_id != "INVALID_WARD" else None
        if "flood" in p or "drainage" in p:
            return NavTarget(tab="flood-risk", ward_id=target_ward, label="Open Flood Risk & Drainage Module")
        if "forecast" in p or "projection" in p:
            return NavTarget(tab="forecasting", ward_id=target_ward, label="Open Demand Forecasts Module")
        if "scenario" in p or "simulation" in p:
            return NavTarget(tab="scenarios", ward_id=target_ward, label="Open Planning Scenarios Module")
        if "gap" in p or "infrastructure" in p or "recommend" in p:
            return NavTarget(tab="infrastructure-gaps", ward_id=target_ward, label="Open Infrastructure Gaps Module")
        if "utility" in p or "water" in p or "sewer" in p:
            return NavTarget(tab="utility-balance", ward_id=target_ward, label="Open Utility Balance Module")
        if "urban" in p or "growth" in p:
            return NavTarget(tab="urban-growth", ward_id=target_ward, label="Open Urban Growth Module")
        if "alert" in p:
            return NavTarget(tab="alerts", ward_id=target_ward, label="Open Real-Time Alerts Module")
        if "report" in p:
            return NavTarget(tab="reports", ward_id=target_ward, label="Open Executive Reports Module")
        if "ward" in p:
            return NavTarget(tab="ward-intel", ward_id=target_ward, label=f"Open Ward Intelligence ({target_ward or 'Registry'})")

        return NavTarget(tab="dashboard", ward_id=target_ward, label="Open Executive Dashboard")

    async def _generate_response(
        self,
        prompt: str,
        intent: str,
        context: ChatContext,
        tool_data: Any,
        rag_snippets: List[Dict[str, str]],
        detected_ward: Optional[str],
        nav_target: Optional[NavTarget],
        scenario_params: Dict[str, float],
        target_year: Optional[int] = None
    ) -> Tuple[str, List[str]]:
        p_lower = prompt.lower()

        if intent == "APPLICATION_HELP" or (intent == "GENERAL_QUERY" and (bool(re.search(r'\b(?:hi|hello|hey|help)\b', p_lower)) or any(k in p_lower for k in ["what is this", "who are you"]))):
            text = (
                "Hello! I'm **CivicAI**, your municipal planning assistant.\n\n"
                "I provide real-time analysis across all **64 administrative wards**:\n"
                "• **Water Supply & Deficits**: Real-time supply vs demand and CPHEEO 135 LPCD compliance\n"
                "• **Demand Forecasting**: 5-year ensemble ML projections (2026–2030)\n"
                "• **Policy Simulations**: 7-stock dynamic what-if scenarios on NRW & population\n"
                "• **Flood & Stormwater**: Drainage density ($\\text{km/km}^2$) and localized waterlogging risk\n"
                "• **CapEx Recommendations**: SSR-calibrated infrastructure investments"
            )
            suggestions = [
                "Which wards need attention?",
                "Explain the current water situation",
                "What are the future demand projections?",
                "Which areas have infrastructure gaps?"
            ]
            return text, suggestions

        if intent == "NAVIGATION_QUERY" and nav_target:
            text = (
                f"Opening **{nav_target.label}**.\n\n"
                f"Click the action button below to navigate directly to the selected municipal module."
            )
            return text, ["Explain the current water situation", "Which wards need attention?"]

        if intent == "OFF_TOPIC" or detected_ward == "INVALID_WARD" or tool_data is None or (isinstance(tool_data, dict) and "error" in tool_data):
            if detected_ward == "INVALID_WARD" or (isinstance(tool_data, dict) and "error" in tool_data):
                text = "I don't have data for that specific ward or year. Please ask about the 64 MTMC administrative wards (Wards 1–64) across 2017–2040."
            elif not (settings.GEMINI_API_KEY or "").strip():
                text = (
                    "General open-ended Q&A requires `GEMINI_API_KEY` to be configured on the backend. "
                    "In local mode, I can answer questions about MTMC's 64 wards, water supply/demand, sewerage, flood risk, "
                    "forecasts (2026–2040), infrastructure gaps, alerts, and policy scenarios."
                )
            else:
                text = "I couldn't reach the AI reasoning service just now. Please try rephrasing or ask about the 64 administrative MTMC wards or current municipal metrics."
            suggestions = [
                "Which wards need attention?",
                "Explain the current water situation",
                "What are the future demand projections?"
            ]
            return text, suggestions

        if any(kw in p_lower for kw in ["algorithm", "model", "methodology", "arima", "xgboost", "random forest", "system dynamics", "how forecasting works", "r1", "b1", "b2"]):
            text = (
                "### 📊 Demand Forecasting & Analytical Methodology\n\n"
                "The application combines multiple analytical approaches with historical municipal telemetry:\n\n"
                "• **ML Forecasts (2026–2030)**: Uses ensemble modeling (ARIMA time-series, XGBoost, and Random Forest) calibrated against past consumption.\n"
                "• **System Dynamics (7-Stock Feedback)**: Simulates feedback loops ($R_1$ Population Growth, $B_1$ Deficit Feedback, $B_2$ Infrastructure Capacity).\n"
                "• **CPHEEO Standard**: Benchmarks daily per-capita availability against the mandated 135 LPCD standard.\n\n"
                "*Source: MTMC Engineering Methodology Reference Docs.*"
            )
            return text, ["Which wards need attention?", "Explain the current water situation", "What are the future demand projections?"]

        if intent == "WATER_QUERY":
            return self._generate_water_response(tool_data, detected_ward, context, prompt, target_year=target_year)

        if intent == "RANKING_QUERY":
            return self._generate_ranking_response(tool_data, context, target_year=target_year)

        if intent == "RECOMMENDATION_QUERY":
            return await self._generate_recommendation_response(tool_data, detected_ward, context)

        if intent == "SEWER_QUERY":
            return self._generate_sewer_response(tool_data, detected_ward, context, target_year=target_year)

        if intent == "FORECAST_QUERY":
            return self._generate_forecast_response(tool_data, detected_ward, context, target_year=target_year)

        if intent == "FLOOD_RISK_QUERY":
            return self._generate_flood_response(tool_data, detected_ward, context, target_year=target_year)

        if intent == "INFRASTRUCTURE_QUERY":
            return self._generate_infrastructure_response(tool_data, context)

        if intent == "URBAN_GROWTH_QUERY":
            return self._generate_growth_response(tool_data, context)

        if intent == "CIVIC_ALERT_QUERY":
            return await self._generate_alert_response(tool_data, detected_ward, context)

        if intent == "WARD_QUERY":
            return self._generate_ward_response(tool_data, detected_ward, context, target_year=target_year, prompt=prompt)

        if intent == "COMPARISON_QUERY":
            return self._generate_comparison_response(prompt, tool_data, context, target_year=target_year)

        if intent in ("SYSTEM_DYNAMICS_QUERY", "SCENARIO_QUERY"):
            return self._generate_scenario_response(tool_data, context, scenario_params)

        return await self._generate_general_response(tool_data, context)

    def _generate_water_response(self, tool_data: Any, detected_ward: Optional[str], context: ChatContext, prompt: str, target_year: Optional[int] = None) -> Tuple[str, List[str]]:
        p_lower = prompt.lower()
        effective_yr = target_year or (tool_data.get("year") if isinstance(tool_data, dict) else None) or context.selected_year or 2025
        if isinstance(tool_data, dict) and "deficit_mld" in tool_data:
            w_name = tool_data.get("ward_name")
            w_no = tool_data.get("ward_no")
            supply = round(float(tool_data.get("water_supply_mld", 0)), 2)
            demand = round(float(tool_data.get("water_demand_mld", 0)), 2)
            deficit = round(float(tool_data.get("deficit_mld", 0)), 2)
            lpcd = round(float(tool_data.get("per_capita_lpcd", 0)), 1)
            status = "🔴 Critical Deficit" if deficit > 0.5 else ("🟡 Moderate Deficit" if deficit > 0 else "🟢 Balanced")

            why_explanation = ""
            if "why" in p_lower or "how" in p_lower:
                why_explanation = (
                    f"\n**Calculation Breakdown**:\n"
                    f"• Water Deficit = Estimated Demand ({demand} MLD) − Available Supply ({supply} MLD) = **{deficit} MLD**\n"
                    f"• Per-Capita Gap: Currently providing **{lpcd} LPCD** against the CPHEEO standard of 135 LPCD.\n"
                )

            text = (
                f"### 💧 Water Balance — {w_name} (Ward {w_no}) ({effective_yr})\n\n"
                f"In **{effective_yr}**, Ward {w_no} had an estimated daily deficit of **{deficit} MLD**.\n\n"
                f"• **Available Water Supply**: **{supply} MLD**\n"
                f"• **Estimated Water Demand**: **{demand} MLD**\n"
                f"• **Per-Capita Availability**: **{lpcd} LPCD** (Benchmark: 135 LPCD)\n"
                f"• **Network Status**: **{status}**\n"
                f"{why_explanation}\n"
                f"{'Requires feeder pipeline augmentation and pressure regulation.' if deficit > 0.5 else 'Water supply meets estimated consumption demand.'}"
            )
        elif isinstance(tool_data, dict):
            total_s = round(float(tool_data.get("total_supply_mld", 0)), 2)
            total_d = round(float(tool_data.get("total_demand_mld", 0)), 2)
            net_def = round(float(tool_data.get("net_deficit_mld", 0)), 2)
            crit_count = tool_data.get("critical_wards_count", 0)
            muni_label = f" ({context.selected_municipality.title()})" if context.selected_municipality and context.selected_municipality != "none" else ""
            text = (
                f"### 💧 Corporation Water Balance Summary{muni_label} ({effective_yr})\n\n"
                f"Across all **64 administrative wards**:\n"
                f"• **Total Water Supply**: **{total_s} MLD**\n"
                f"• **Total Water Demand**: **{total_d} MLD**\n"
                f"• **Net Deficit**: **{net_def} MLD**\n"
                f"• **Critical Deficit Wards**: **{crit_count} wards** requiring immediate intervention\n\n"
                f"Peak summer demand creates distribution bottlenecks primarily in peripheral wards, where transmission losses exacerbate supply shortages."
            )
        else:
            text = "Water balance data is currently being updated from telemetry logs."

        return text, ["Which wards need attention?", "What are the future demand projections?", "Which areas have infrastructure gaps?"]

    def _generate_ranking_response(self, tool_data: Any, context: ChatContext, target_year: Optional[int] = None) -> Tuple[str, List[str]]:
        effective_yr = target_year or context.selected_year or 2025
        if isinstance(tool_data, list) and len(tool_data) > 0:
            text = f"### 📊 Top {len(tool_data)} Wards by Water Supply Deficit ({effective_yr})\n\n"
            text += "| Rank | Ward | Demand | Supply | Deficit (MLD) | Population |\n"
            text += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
            for i, w in enumerate(tool_data, start=1):
                pop_val = int(w.get('population', 0))
                text += f"| **#{i}** | **{w.get('ward_name')}** (W{w.get('ward_no')}) | {w.get('water_demand_mld')} MLD | {w.get('water_supply_mld')} MLD | **🔴 {w.get('deficit_mld')} MLD** | {pop_val:,} |\n"
            text += "\n*Source: MTMC Supabase Live Telemetry Database.*"
            return text, ["What should the municipality do?", "Explain the current water situation"]
        return "Ward ranking data is currently being recomputed.", ["Explain the current water situation"]

    async def _generate_recommendation_response(self, tool_data: Any, detected_ward: Optional[str], context: ChatContext) -> Tuple[str, List[str]]:
        if isinstance(tool_data, list) and len(tool_data) > 0:
            w_obj = (await self.tools.db_manager.get_ward_by_id(detected_ward)) if (detected_ward and detected_ward != "INVALID_WARD") else None
            title_suffix = f" — {w_obj.get('ward_name')} (Ward {w_obj.get('ward_no')})" if w_obj else " (Prioritized Civic Actions)"
            text = f"### 🛠️ Infrastructure Recommendations{title_suffix}\n\n"
            text += "| Ward | Category | Severity | Recommended Action | Est. CapEx | Urgency |\n"
            text += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
            for r in tool_data[:5]:
                w_label = f"Ward {r.get('ward_no')}"
                sev = f"🔴 {r.get('severity')}" if r.get("severity") == "CRITICAL" else f"🟡 {r.get('severity')}"
                cost = f"₹{r.get('estimated_budget_lakhs')} L"
                text += f"| **{w_label}** | {r.get('category')} | {sev} | {r.get('recommended_action')[:40]}... | **{cost}** | {r.get('urgency_window')} |\n"
            text += "\n*Source: MTMC Capital Investment & Recommendation Engine (SSR-calibrated).*"
            return text, ["Which wards need attention?", "Explain the current water situation"]
        return "No high-urgency capital interventions are logged for this scope.", ["Explain the current water situation"]

    def _generate_sewer_response(self, tool_data: Any, detected_ward: Optional[str], context: ChatContext, target_year: Optional[int] = None) -> Tuple[str, List[str]]:
        effective_yr = target_year or (tool_data.get("year") if isinstance(tool_data, dict) else None) or context.selected_year or 2025
        if isinstance(tool_data, dict) and "sewer_demand_mld" in tool_data and "ward_id" in tool_data:
            w_name = tool_data.get("ward_name")
            w_no = tool_data.get("ward_no")
            dem = round(float(tool_data.get("sewer_demand_mld", 0)), 2)
            cov = round(float(tool_data.get("sewer_coverage_pct", 0)), 1)
            conn = int(tool_data.get("ugd_connected_households") or 0)
            text = (
                f"### 🚽 Sewerage & Wastewater — {w_name} (Ward {w_no}) ({effective_yr})\n\n"
                f"• **Wastewater Generation**: **{dem} MLD**\n"
                f"• **Underground Sewerage Coverage**: **{cov}%**\n"
                f"• **Connected Households**: **{conn:,}**\n\n"
                f"Sewage generation is estimated based on standard return flow factors (80%) relative to domestic water consumption."
            )
        elif isinstance(tool_data, dict):
            gen = round(float(tool_data.get("total_sewerage_generation_mld", 0)), 2)
            cap = round(float(tool_data.get("total_stp_capacity_mld", 0)), 2)
            util = round(float(tool_data.get("stp_utilization_percentage", 0)), 1)
            text = (
                f"### 🚽 Sewage Treatment Status ({effective_yr})\n\n"
                f"• **Total Sewage Generation**: **{gen} MLD**\n"
                f"• **STP Treatment Capacity**: **{cap} MLD**\n"
                f"• **STP Capacity Utilization**: **{util}%**\n\n"
                f"Centralized treatment plants are operating near peak capacity threshold during maximum flow hours."
            )
        else:
            text = "Sewerage infrastructure metrics are being compiled."

        return text, ["What are the future demand projections?", "Which areas have infrastructure gaps?"]

    def _generate_forecast_response(
        self,
        tool_data: Any,
        detected_ward: Optional[str],
        context: ChatContext,
        target_year: Optional[int] = None
    ) -> Tuple[str, List[str]]:
        if isinstance(tool_data, dict):
            target_name = tool_data.get("target") or (detected_ward if detected_ward and detected_ward != "INVALID_WARD" else "Corporation")
            forecasts = tool_data.get("forecasts") or tool_data.get("forecasts_2026_2030", [])
            avail_years = sorted(int(f.get("year", 0)) for f in forecasts if f.get("year"))
            min_avail = avail_years[0] if avail_years else 2026
            max_avail = avail_years[-1] if avail_years else 2040

            # If user explicitly asked for a future year (e.g. 2028, 2035)
            if target_year and min_avail <= target_year <= max_avail:
                match_row = next((f for f in forecasts if int(f.get("year", 0)) == target_year), None)
                if match_row:
                    is_specific_ward = bool(match_row.get("ward_no")) or (detected_ward and detected_ward != "INVALID_WARD" and detected_ward.lower() not in ("all", "corporation"))

                    if is_specific_ward and match_row.get("ward_no"):
                        w_name = match_row.get("ward_name") or target_name
                        w_no = match_row.get("ward_no")
                        pop = int(match_row.get("population_forecast") or match_row.get("population_total") or 0)
                        households = int(match_row.get("households_total") or (pop // 4 if pop else 0))
                        density = round(float(match_row.get("population_density") or 0), 1)
                        builtup = round(float(match_row.get("builtup_percentage") or 0), 1)
                        w_demand = round(float(match_row.get("water_demand_forecast_mld") or match_row.get("water_demand_mld") or 0), 2)
                        w_supply = round(float(match_row.get("water_supply_mld") or match_row.get("pumping_capacity_mld") or 0), 2)
                        deficit = round(float(match_row.get("simulated_supply_deficit") or max(0.0, w_demand - w_supply)), 2)
                        sewer_cov = round(float(match_row.get("sewer_coverage_percentage") or 0), 1)
                        drain_len = round(float(match_row.get("drainage_length_km") or 0), 1)
                        s_demand = round(float(match_row.get("sewer_demand_forecast_mld") or 0), 2)

                        status_badge = "🔴 Critical Deficit" if deficit > 0.5 else ("🟡 Moderate Deficit" if deficit > 0 else "🟢 Balanced")

                        text = (
                            f"### 🔮 Projected Ward Profile — {w_name} (Ward {w_no}) ({target_year})\n\n"
                            f"| Metric / Indicator | Value |\n"
                            f"| :--- | :--- |\n"
                            f"| **Projected Population ({target_year})** | **{pop:,}** residents (ML Ensemble) |\n"
                            f"| **Projected Households** | **{households:,}** units |\n"
                            f"| **Population Density** | **{density} per km²** |\n"
                            f"| **Projected Built-up Footprint** | **{builtup}%** |\n"
                            f"| **Water Supply vs Demand** | **{w_supply} MLD** supply vs **{w_demand} MLD** projected demand |\n"
                            f"| **Projected Water Deficit** | **{deficit} MLD** shortfall ({status_badge}) |\n"
                            f"| **Projected Sewerage Coverage** | **{sewer_cov}%** |\n"
                            f"| **Projected Sewage Generation** | **{s_demand} MLD** |\n"
                            f"| **Drainage Network** | **{drain_len} km** |\n\n"
                            f"Ward {w_no} is projected to serve {pop:,} residents in {target_year} with a satellite built-up footprint of {builtup}%."
                        )
                    else:
                        p_f = int(match_row.get("population_forecast", 0))
                        w_f = round(float(match_row.get("water_demand_forecast_mld", 0)), 2)
                        s_f = round(float(match_row.get("sewer_demand_forecast_mld", 0)), 2)

                        text = f"### 📈 Projected Demand — {target_name} ({target_year})\n\n"
                        text += f"For year **{target_year}**, the live ML ensemble models project:\n\n"
                        text += f"• **Projected Population**: **{p_f:,}** residents\n"
                        text += f"• **Projected Water Demand**: **{w_f} MLD**\n"
                        text += f"• **Projected Sewage Generation**: **{s_f} MLD**\n\n"

                    # Show surrounding multi-year context window (+/- 2 years)
                    context_rows = [f for f in forecasts if abs(int(f.get("year", 0)) - target_year) <= 2]
                    if context_rows:
                        min_c = min(int(r['year']) for r in context_rows)
                        max_c = max(int(r['year']) for r in context_rows)
                        text += f"\n\n#### 📋 Multi-Year Trajectory ({min_c}–{max_c})\n\n"
                        text += "| Year | Projected Population | Projected Water Demand (MLD) | Projected Sewage (MLD) |\n"
                        text += "| :--- | :--- | :--- | :--- |\n"
                        for f in context_rows:
                            pf = int(f.get("population_forecast", 0))
                            wf = round(float(f.get("water_demand_forecast_mld", 0)), 2)
                            sf = round(float(f.get("sewer_demand_forecast_mld", 0)), 2)
                            highlight = f"**{f.get('year')}**" if int(f.get("year", 0)) == target_year else f"{f.get('year')}"
                            text += f"| {highlight} | {pf:,} | **{wf} MLD** | **{sf} MLD** |\n"

                    text += "\n\n*Source: MTMC Live ML Ensemble (ARIMA + XGBoost + Random Forest).*"
                    next_suggest = target_year + 1 if target_year < max_avail else target_year - 1
                    return text, [
                        f"What about {next_suggest}?",
                        "Explain the current water situation",
                        "Which wards need attention?"
                    ]

            # Default multi-year view across all forecast years
            display_rows = forecasts[:15]
            min_yr = display_rows[0].get("year", min_avail) if display_rows else min_avail
            max_yr = display_rows[-1].get("year", max_avail) if display_rows else max_avail
            text = f"### 📈 Future Demand Projections — {target_name} ({min_yr}–{max_yr})\n\n"
            text += "| Year | Projected Population | Projected Water Demand (MLD) | Projected Sewage (MLD) |\n"
            text += "| :--- | :--- | :--- | :--- |\n"
            for f in display_rows:
                p_f = int(f.get('population_forecast', 0))
                w_f = round(float(f.get('water_demand_forecast_mld', 0)), 2)
                s_f = round(float(f.get('sewer_demand_forecast_mld', 0)), 2)
                text += f"| **{f.get('year')}** | {p_f:,} | **{w_f} MLD** | **{s_f} MLD** |\n"
            text += (
                "\n**Projection Summary**: Demand is forecasted using an ensemble of ARIMA, XGBoost, and Random Forest models.\n"
                "*Source: MTMC ML Forecasting Engine.*"
            )
            return text, ["Which wards need attention?", "Explain the current water situation", "Which areas have infrastructure gaps?"]
        return "Demand forecast projections could not be retrieved.", ["Which wards need attention?"]

    def _generate_flood_response(self, tool_data: Any, detected_ward: Optional[str], context: ChatContext, target_year: Optional[int] = None) -> Tuple[str, List[str]]:
        effective_yr = target_year or (tool_data.get("year") if isinstance(tool_data, dict) else None) or context.selected_year or 2025
        if isinstance(tool_data, dict) and "drainage_density_km_km2" in tool_data:
            w_name = tool_data.get("ward_name")
            w_no = tool_data.get("ward_no")
            density = round(float(tool_data.get("drainage_density_km_km2", 0)), 2)
            length = round(float(tool_data.get("drainage_length_km", 0)), 1)
            risk = tool_data.get("risk_level", "MODERATE")
            rain = round(float(tool_data.get("annual_rainfall_mm", 0)), 1)
            builtup = round(float(tool_data.get("builtup_pct", 0)), 1)

            text = (
                f"### 🌧️ Flood Risk & Drainage — {w_name} (Ward {w_no}) ({effective_yr})\n\n"
                f"• **Risk Classification**: **{risk} RISK**\n"
                f"• **Drainage Network Density**: **{density} km/km²**\n"
                f"• **Drainage Network Length**: **{length} km**\n"
                f"• **Built-up Footprint**: **{builtup}%**\n"
                f"• **Average Annual Rainfall**: **{rain} mm**\n\n"
                f"Wards with lower drainage density relative to built-up area experience increased vulnerability to localized waterlogging during peak monsoon rainfall."
            )
        elif isinstance(tool_data, dict):
            text = (
                f"### 🌧️ Flood Risk & Stormwater Overview ({effective_yr})\n\n"
                f"• **Flood-Prone Hotspots**: **{tool_data.get('drainage_summary', {}).get('flood_prone_hotspots_count', 8)} wards** identified\n"
                f"• **Average Annual Rainfall**: **{round(float(tool_data.get('weather_summary', {}).get('average_annual_rainfall_mm', 950)), 1)} mm**\n"
                f"• **High-Risk Period**: Peak monsoon (July–September)\n\n"
                f"Drainage network expansion is prioritized for low-lying residential sectors."
            )
        else:
            text = "Flood risk analysis is currently unavailable."

        return text, ["Which wards need attention?", "Which areas have infrastructure gaps?"]

    def _generate_infrastructure_response(self, tool_data: Any, context: ChatContext) -> Tuple[str, List[str]]:
        if isinstance(tool_data, list) and len(tool_data) > 0:
            text = f"### ⚠️ Prioritized Infrastructure Gaps ({context.selected_year or 2025})\n\n"
            text += "| Ward | Service Sector | Deficit Indicator | Priority Level | Estimated CapEx |\n"
            text += "| :--- | :--- | :--- | :--- | :--- |\n"
            for g in tool_data[:5]:
                cost = round(float(g.get('estimatedCostSsrLakhs', 0)), 1)
                text += f"| **{g.get('wardName', g.get('wardId'))}** | {g.get('domain')} | {g.get('evidence')} | **{g.get('severity')}** | ₹{cost} Lakhs |\n"
            text += "\nCapital investment priorities are calculated based on service deficits and standard schedule of rates."
            return text, ["Which wards need attention?", "Explain the current water situation"]
        return "No high-priority infrastructure gaps are currently logged.", ["Which wards need attention?"]

    def _generate_growth_response(self, tool_data: Any, context: ChatContext) -> Tuple[str, List[str]]:
        if isinstance(tool_data, list) and len(tool_data) > 0:
            text = "### 🛰️ Urban Expansion Trends\n\n"
            text += "| Ward | Baseline Built-up | Current Built-up | Net Growth (Ha) | Annual Rate |\n"
            text += "| :--- | :--- | :--- | :--- | :--- |\n"
            for g in tool_data[:6]:
                ha = round(float(g.get('builtup_growth_km2', 0)) * 100.0, 1)
                rate = round(float(g.get('expansion_rate_annual_pct', 0)), 2)
                text += f"| **{g.get('ward_name')}** | {g.get('builtup_start_pct')}% | {g.get('builtup_end_pct')}% | **{ha} Ha** | **+{rate}%/yr** |\n"
            text += "\nPeripheral growth corridors experience rapid land conversion, requiring proactive utility trunkline planning."
            return text, ["What are the future demand projections?", "Which areas have infrastructure gaps?"]
        return "Temporal satellite growth data is unavailable.", ["Which wards need attention?"]

    async def _generate_alert_response(self, tool_data: Any, detected_ward: Optional[str], context: ChatContext) -> Tuple[str, List[str]]:
        if isinstance(tool_data, list):
            w_obj = (await self.tools.db_manager.get_ward_by_id(detected_ward)) if (detected_ward and detected_ward != "INVALID_WARD") else None
            filtered_alerts = tool_data
            if detected_ward and w_obj:
                w_no = w_obj.get("ward_no")
                filtered_alerts = [a for a in tool_data if a.get("ward_id") == detected_ward or a.get("ward_no") == w_no]

            if detected_ward and w_obj:
                w_name = w_obj.get("ward_name", detected_ward)
                w_no = w_obj.get("ward_no")
                if filtered_alerts:
                    text = f"### 🚨 Active Civic Alerts — {w_name} (Ward {w_no})\n\n"
                    text += "| Severity | Alert Type | Recorded Value | Threshold | Recommended Action |\n"
                    text += "| :--- | :--- | :--- | :--- | :--- |\n"
                    for a in filtered_alerts:
                        sev_badge = "🔴 CRITICAL" if a.get("severity") == "CRITICAL" else "🟡 WARNING"
                        text += f"| {sev_badge} | {a.get('type')} | **{a.get('current_value')}** | {a.get('threshold')} | {a.get('recommended_action')} |\n"
                    text += f"\nOperational teams are dispatched to resolve high-severity stress alerts for Ward {w_no}."
                else:
                    text = (
                        f"### 🟢 Civic Alert Status — {w_name} (Ward {w_no})\n\n"
                        f"There are currently **no active critical alerts** or stress warnings logged for **{w_name}** in {context.selected_year or 2025}. "
                        f"Water quality and infrastructure operation conform to standard municipal benchmarks."
                    )
            else:
                text = f"### 🚨 Active Corporation Civic Alerts ({len(tool_data)} Warnings Active)\n\n"
                text += "| Ward | Alert Type | Severity | Recorded Value | Threshold | Recommended Action |\n"
                text += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
                for a in tool_data[:6]:
                    sev_badge = "🔴 CRITICAL" if a.get("severity") == "CRITICAL" else "🟡 WARNING"
                    text += f"| **Ward {a.get('ward_no')}** | {a.get('type')} | {sev_badge} | **{a.get('current_value')}** | {a.get('threshold')} | {a.get('recommended_action')[:45]}... |\n"
                text += "\nHigh water deficits and monsoon stormwater runoff account for the majority of active warning logs."

            return text, ["Which wards need attention?", "Which areas have infrastructure gaps?"]
        return "Civic alert logs are currently clear.", ["Explain the current water situation"]

    def _generate_ward_response(self, tool_data: Any, detected_ward: Optional[str], context: ChatContext, target_year: Optional[int] = None, prompt: str = "") -> Tuple[str, List[str]]:
        if isinstance(tool_data, dict):
            ward_info = tool_data.get("ward_info", {})
            if ward_info:
                w_name = ward_info.get("ward_name")
                w_no = ward_info.get("ward_no")
                year_val = ward_info.get("year") or target_year or context.selected_year or 2025
                pop = ward_info.get("population_total", 0)
                households = ward_info.get("households_total", 0)
                density = round(float(ward_info.get("population_density", 0)), 1)
                builtup = round(float(ward_info.get("builtup_percentage", 0)), 1)
                w_supply = round(float(ward_info.get("water_supply_mld", 0)), 2)
                w_demand = round(float(ward_info.get("water_demand_mld", 0)), 2)
                deficit = round(max(0.0, w_demand - w_supply), 2)
                sewer_cov = round(float(ward_info.get("sewer_coverage_percentage", 0)), 1)
                drain_len = round(float(ward_info.get("drainage_length_km", 0)), 1)

                p_lower = prompt.lower()
                history_rows = tool_data.get("history_9yr", [])
                history_section = ""
                if any(k in p_lower for k in ["history", "historical", "trend", "past", "timeline"]) and history_rows:
                    history_section = f"\n\n#### 📜 9-Year Historical Telemetry (2017–2025)\n\n"
                    history_section += "| Year | Population | Water Demand | Water Supply | Deficit (MLD) | Built-up Area |\n"
                    history_section += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
                    for h in sorted(history_rows, key=lambda x: x.get("year", 0)):
                        h_yr = h.get("year")
                        h_pop = int(h.get("population_total", 0))
                        h_dem = round(float(h.get("water_demand_mld", 0)), 2)
                        h_sup = round(float(h.get("water_supply_mld", 0)), 2)
                        h_def = round(max(0.0, h_dem - h_sup), 2)
                        h_built = round(float(h.get("builtup_area_km2", 0) or h.get("builtup_percentage", 0)), 2)
                        bold = "**" if h_yr == year_val else ""
                        history_section += f"| {bold}{h_yr}{bold} | {bold}{h_pop:,}{bold} | {bold}{h_dem} MLD{bold} | {bold}{h_sup} MLD{bold} | {bold}{h_def} MLD{bold} | {h_built} |\n"

                text = (
                    f"### 🏙️ Ward Profile — {w_name} (Ward {w_no}) ({year_val})\n\n"
                    f"| Metric / Indicator | Value |\n"
                    f"| :--- | :--- |\n"
                    f"| **Population ({year_val})** | **{pop:,}** residents |\n"
                    f"| **Households** | **{households:,}** units |\n"
                    f"| **Population Density** | **{density} per km²** |\n"
                    f"| **Built-up Footprint** | **{builtup}%** |\n"
                    f"| **Water Supply vs Demand** | **{w_supply} MLD** supply vs **{w_demand} MLD** demand |\n"
                    f"| **Water Deficit** | **{deficit} MLD** shortfall ({'🔴 Critical' if deficit > 0.5 else '🟢 Balanced'}) |\n"
                    f"| **Sewerage Coverage** | **{sewer_cov}%** |\n"
                    f"| **Drainage Network** | **{drain_len} km** |\n\n"
                    f"Ward {w_no} served {pop:,} residents in {year_val} with a satellite built-up footprint of {builtup}%."
                    f"{history_section}"
                )
                return text, ["What are the future demand projections?", "Which wards need attention?", "Compare Ward 3 and Ward 7"]
        return "Ward demographics are being updated.", ["Which wards need attention?"]

    def _generate_comparison_response(self, prompt: str, tool_data: Any, context: ChatContext, target_year: Optional[int] = None) -> Tuple[str, List[str]]:
        effective_yr = target_year or (tool_data.get("year") if isinstance(tool_data, dict) else None) or context.selected_year or 2025
        if isinstance(tool_data, dict):
            w1 = tool_data.get("ward_1", {})
            w2 = tool_data.get("ward_2", {})
            if "error" not in w1 and "error" not in w2:
                name1 = w1.get("ward_name", "Ward 1")
                name2 = w2.get("ward_name", "Ward 2")
                dem1 = round(float(w1.get("water_demand_mld", 0)), 2)
                dem2 = round(float(w2.get("water_demand_mld", 0)), 2)
                supp1 = round(float(w1.get("water_supply_mld", 0)), 2)
                supp2 = round(float(w2.get("water_supply_mld", 0)), 2)
                pop1 = int(w1.get("population_total", 0))
                pop2 = int(w2.get("population_total", 0))
                sewer1 = round(float(w1.get("sewer_coverage_percentage", 0)), 1)
                sewer2 = round(float(w2.get("sewer_coverage_percentage", 0)), 1)
                built1 = round(float(w1.get("builtup_percentage", 0)), 1)
                built2 = round(float(w2.get("builtup_percentage", 0)), 1)
                drain1 = round(float(w1.get("drainage_density_km_km2", 0)), 2)
                drain2 = round(float(w2.get("drainage_density_km_km2", 0)), 2)

                p_lower = prompt.lower()
                answer_lead = ""
                if "higher" in p_lower or "greater" in p_lower or "which one" in p_lower:
                    if "demand" in p_lower or "water" in p_lower:
                        higher_name = name1 if dem1 >= dem2 else name2
                        higher_val = max(dem1, dem2)
                        answer_lead = f"**{higher_name}** has higher water demand at **{higher_val} MLD** (vs {min(dem1, dem2)} MLD).\n\n"
                    elif "pop" in p_lower or "resident" in p_lower:
                        higher_name = name1 if pop1 >= pop2 else name2
                        answer_lead = f"**{higher_name}** has a larger population with **{max(pop1, pop2):,} residents**.\n\n"

                text = (
                    f"### 📊 Ward Comparison — {name1} vs {name2} ({effective_yr})\n\n"
                    f"{answer_lead}"
                    f"| Indicator | {name1} | {name2} |\n"
                    f"| :--- | :--- | :--- |\n"
                    f"| **Population ({effective_yr})** | {pop1:,} | {pop2:,} |\n"
                    f"| **Water Supply** | {supp1} MLD | {supp2} MLD |\n"
                    f"| **Water Demand** | {dem1} MLD | {dem2} MLD |\n"
                    f"| **Sewerage Coverage** | {sewer1}% | {sewer2}% |\n"
                    f"| **Built-up Area** | {built1}% | {built2}% |\n"
                    f"| **Drainage Density** | {drain1} km/km² | {drain2} km/km² |\n"
                )
                return text, ["Which wards need attention?", "Explain the current water situation"]
        return "I don't have data for that specific request. Please try asking about the 64 administrative MTMC wards or current municipal metrics.", ["Which wards need attention?", "Explain the current water situation"]

    def _generate_scenario_response(self, tool_data: Any, context: ChatContext, scenario_params: Dict[str, float]) -> Tuple[str, List[str]]:
        if isinstance(tool_data, list) and len(tool_data) > 0:
            param_notes = []
            if "nrw" in scenario_params:
                param_notes.append(f"NRW Loss: **{scenario_params['nrw']}%**")
            if "pop_growth_multiplier" in scenario_params:
                param_notes.append(f"Population Growth: **{scenario_params['pop_growth_multiplier']:.2f}x**")
            if "lpcd" in scenario_params:
                param_notes.append(f"Per-Capita Norm: **{scenario_params['lpcd']} LPCD**")
            if "water_reuse" in scenario_params:
                param_notes.append(f"Wastewater Reuse: **{scenario_params['water_reuse']}%**")

            param_str = f" ({', '.join(param_notes)})" if param_notes else ""

            text = f"### 🔄 Policy Scenario Simulation (2026–2030){param_str}\n\n"
            text += "| Year | Ward | Projected Population | Water Demand | Required Supply | Estimated Shortfall |\n"
            text += "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
            for s in tool_data[:5]:
                pop_s = int(s.get('population_stock', 0))
                dem_s = round(float(s.get('total_demand', 0)), 2)
                supp_s = round(float(s.get('required_supply', 0)), 2)
                short_s = round(float(s.get('shortage_deficit', 0)), 2)
                text += f"| **{s.get('year')}** | Ward {s.get('ward_no')} | {pop_s:,} | {dem_s} MLD | **{supp_s} MLD** | **{short_s} MLD** |\n"
            text += "\n*Source: MTMC 7-Stock System Dynamics Simulation Engine.*"
            return text, ["Which wards need attention?", "What are the future demand projections?"]
        return "Scenario simulation outputs are being recomputed.", ["Which wards need attention?"]

    async def _generate_general_response(self, tool_data: Any, context: ChatContext) -> Tuple[str, List[str]]:
        exec_summary = await self.tools.get_dashboard_summary(context.selected_year or 2025)
        text = (
            f"### 🏛️ Municipal Overview ({context.selected_year or 2025})\n\n"
            f"Across the **64 administrative wards**:\n"
            f"• **Total Water Demand**: **{exec_summary.get('water_demand_mld')} MLD** vs Supply **{exec_summary.get('water_supply_mld')} MLD** (Net Deficit: **{exec_summary.get('net_water_deficit_mld')} MLD**)\n"
            f"• **Critical Deficit Wards**: **{exec_summary.get('critical_water_wards')} wards** requiring priority capacity augmentation\n"
            f"• **Sewerage Generation**: **{exec_summary.get('sewer_generation_mld')} MLD** (STP Utilization: **{exec_summary.get('stp_utilization_pct')}%**)\n"
            f"• **Active Alerts**: **{exec_summary.get('active_alerts_count')} warning logs**\n\n"
            "How can I assist your municipal planning analysis?"
        )
        return text, ["Which wards need attention?", "Explain the current water situation", "What are the future demand projections?"]
