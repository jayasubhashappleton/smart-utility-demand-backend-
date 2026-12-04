import os
import re
import asyncio
import logging
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional
import numpy as np

from core.config import settings
from database.db_manager import DatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SystemDynamicsEngine")

# CPHEEO normative constants (sourced from central settings)
CPHEEO_LPCD = getattr(settings, "CPHEEO_WATER_DEMAND_LPCD", 135.0)
CPHEEO_SEWER_FACTOR = getattr(settings, "SEWAGE_RETURN_FACTOR", 0.80)
PEAKING_FACTOR = getattr(settings, "PEAKING_FACTOR", 1.08)
SEWER_SAFETY_BUFFER = getattr(settings, "SEWER_SAFETY_BUFFER", 1.05)


@dataclass
class SDParameters:
    """Policy levers and baseline structural assumptions for SD simulation."""
    birth_rate_pct: float = 1.6
    death_rate_pct: float = 0.6
    base_migration_rate_pct: float = 1.0
    stress_sensitivity: float = 0.6
    target_lpcd: float = CPHEEO_LPCD
    nrw_target_pct: float = 20.0
    sewer_coverage_fraction: float = 0.92
    investment_aggressiveness: float = 0.35
    construction_delay_years: float = 3.0
    sewer_adjustment_years: float = 3.5
    capacity_depreciation_pct: float = 1.5
    perception_delay_years: float = 2.0

    # Extended sectoral & climate parameters
    residential_growth_pct: float = 2.0
    commercial_growth_pct: float = 2.5
    industrial_growth_pct: float = 1.8
    builtup_growth_pct: float = 1.5
    rainfall_mm: float = 1024.0
    temperature_c: float = 30.0
    new_projects_mld: float = 0.0
    water_reuse_mld: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "label": "Scenario 1 — Baseline",
        "description": "Baseline demographic and investment trajectory consistent with ML Ensemble forecast and normal parameters.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.0,
            stress_sensitivity=0.6, target_lpcd=135.0, nrw_target_pct=20.0,
            sewer_coverage_fraction=0.92, investment_aggressiveness=0.35,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=0.0, water_reuse_mld=0.0
        ),
    },
    "high_growth": {
        "label": "Scenario 2 — High Population Growth",
        "description": "Accelerated population growth rate leading to higher demographic stress.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=2.8,
            stress_sensitivity=0.6, target_lpcd=135.0, nrw_target_pct=20.0,
            sewer_coverage_fraction=0.92, investment_aggressiveness=0.35,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=0.0, water_reuse_mld=0.0
        ),
    },
    "conservation": {
        "label": "Scenario 3 — Water Conservation",
        "description": "Reduced per-capita consumption and improved water reuse/efficiency.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.0,
            stress_sensitivity=0.6, target_lpcd=120.0, nrw_target_pct=10.0,
            sewer_coverage_fraction=0.92, investment_aggressiveness=0.35,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=0.0, water_reuse_mld=3.0
        ),
    },
    "drought": {
        "label": "Scenario 4 — Water Stress / Drought",
        "description": "Reduced available water supply capacity simulating severe climatic drought.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.0,
            stress_sensitivity=0.6, target_lpcd=135.0, nrw_target_pct=20.0,
            sewer_coverage_fraction=0.92, investment_aggressiveness=0.35,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=500.0, temperature_c=33.5, new_projects_mld=0.0, water_reuse_mld=0.0
        ),
    },
    "expansion": {
        "label": "Scenario 5 — Infrastructure Expansion",
        "description": "Aggressive municipal CapEx investments expanding water supply and wastewater treatment capacity.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.0,
            stress_sensitivity=0.6, target_lpcd=135.0, nrw_target_pct=15.0,
            sewer_coverage_fraction=0.95, investment_aggressiveness=0.75,
            construction_delay_years=2.0, sewer_adjustment_years=2.0,
            capacity_depreciation_pct=1.0, perception_delay_years=1.5,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=5.0, water_reuse_mld=2.0
        ),
    },
    "conservative": {
        "label": "Scenario — Conservative",
        "description": "Lower population migration with strict water efficiency.",
        "params": dict(
            birth_rate_pct=1.4, death_rate_pct=0.6, base_migration_rate_pct=0.7,
            stress_sensitivity=0.6, target_lpcd=120.0, nrw_target_pct=15.0,
            sewer_coverage_fraction=0.90, investment_aggressiveness=0.30,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=1.5, commercial_growth_pct=2.0,
            industrial_growth_pct=1.5, builtup_growth_pct=1.2,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=0.0, water_reuse_mld=1.5
        ),
    },
    "business as usual": {
        "label": "Scenario — Business as Usual",
        "description": "Standard demographic growth and normative CPHEEO standards.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.0,
            stress_sensitivity=0.6, target_lpcd=135.0, nrw_target_pct=20.0,
            sewer_coverage_fraction=0.92, investment_aggressiveness=0.35,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=0.0, water_reuse_mld=0.0
        ),
    },
    "planned growth": {
        "label": "Scenario — Planned Growth",
        "description": "Moderate managed expansion with planned civic improvements.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.15,
            stress_sensitivity=0.6, target_lpcd=140.0, nrw_target_pct=18.0,
            sewer_coverage_fraction=0.93, investment_aggressiveness=0.45,
            construction_delay_years=2.5, sewer_adjustment_years=3.0,
            capacity_depreciation_pct=1.5, perception_delay_years=2.0,
            residential_growth_pct=2.3, commercial_growth_pct=2.8,
            industrial_growth_pct=2.0, builtup_growth_pct=1.8,
            rainfall_mm=1024.0, temperature_c=30.0, new_projects_mld=2.0, water_reuse_mld=0.5
        ),
    },
    "rapid development": {
        "label": "Scenario — Rapid Development",
        "description": "Rapid in-migration and swift urban built-up expansion.",
        "params": dict(
            birth_rate_pct=1.8, death_rate_pct=0.6, base_migration_rate_pct=2.5,
            stress_sensitivity=0.6, target_lpcd=160.0, nrw_target_pct=25.0,
            sewer_coverage_fraction=0.90, investment_aggressiveness=0.50,
            construction_delay_years=3.0, sewer_adjustment_years=3.5,
            capacity_depreciation_pct=1.8, perception_delay_years=1.8,
            residential_growth_pct=3.5, commercial_growth_pct=4.0,
            industrial_growth_pct=3.0, builtup_growth_pct=3.0,
            rainfall_mm=1024.0, temperature_c=30.5, new_projects_mld=0.0, water_reuse_mld=0.2
        ),
    },
    "water stressed": {
        "label": "Scenario — Water Stressed",
        "description": "High per capita consumption combined with elevated physical network loss.",
        "params": dict(
            birth_rate_pct=1.6, death_rate_pct=0.6, base_migration_rate_pct=1.1,
            stress_sensitivity=0.7, target_lpcd=155.0, nrw_target_pct=30.0,
            sewer_coverage_fraction=0.88, investment_aggressiveness=0.30,
            construction_delay_years=3.5, sewer_adjustment_years=4.0,
            capacity_depreciation_pct=2.0, perception_delay_years=1.5,
            residential_growth_pct=2.0, commercial_growth_pct=2.5,
            industrial_growth_pct=1.8, builtup_growth_pct=1.5,
            rainfall_mm=750.0, temperature_c=32.0, new_projects_mld=0.0, water_reuse_mld=0.0
        ),
    },
}


# ==========================================
# Causal Loop Diagram (CLD) Structure
# ==========================================

def get_cld_structure() -> Dict[str, Any]:
    """Returns nodes, links, and feedback loop definitions for visualization and analysis."""
    nodes = [
        {"id": "pop", "label": "Total Population", "type": "stock"},
        {"id": "births", "label": "Birth Rate", "type": "flow"},
        {"id": "deaths", "label": "Death Rate", "type": "flow"},
        {"id": "migration", "label": "Net In-Migration", "type": "flow"},
        {"id": "water_demand", "label": "Water Demand (MLD)", "type": "stock"},
        {"id": "water_capacity", "label": "Water Supply Capacity (MLD)", "type": "stock"},
        {"id": "water_stress", "label": "Water Stress Index", "type": "auxiliary"},
        {"id": "sewer_demand", "label": "Sewerage Generation (MLD)", "type": "stock"},
        {"id": "sewer_capacity", "label": "STP Capacity (MLD)", "type": "stock"},
        {"id": "sewer_stress", "label": "Sewer Capacity Deficit", "type": "auxiliary"},
        {"id": "capex_investment", "label": "CapEx Infrastructure Investment", "type": "auxiliary"},
        {"id": "builtup_area", "label": "Built-up Area (km2)", "type": "stock"},
        {"id": "housing", "label": "Housing Stock", "type": "stock"},
    ]

    links = [
        {"source": "births", "target": "pop", "polarity": "+", "label": "Increases"},
        {"source": "pop", "target": "births", "polarity": "+", "label": "Reinforces"},
        {"source": "deaths", "target": "pop", "polarity": "-", "label": "Decreases"},
        {"source": "migration", "target": "pop", "polarity": "+", "label": "Increases"},
        {"source": "pop", "target": "water_demand", "polarity": "+", "label": "Drives Demand"},
        {"source": "water_demand", "target": "water_stress", "polarity": "+", "label": "Increases Stress"},
        {"source": "water_capacity", "target": "water_stress", "polarity": "-", "label": "Relieves Stress"},
        {"source": "water_stress", "target": "migration", "polarity": "-", "label": "Deters In-Migration"},
        {"source": "water_stress", "target": "capex_investment", "polarity": "+", "label": "Triggers Investment"},
        {"source": "capex_investment", "target": "water_capacity", "polarity": "+", "label": "Expands Capacity"},
        {"source": "pop", "target": "sewer_demand", "polarity": "+", "label": "Generates Sewage"},
        {"source": "sewer_demand", "target": "sewer_stress", "polarity": "+", "label": "Increases Deficit"},
        {"source": "sewer_capacity", "target": "sewer_stress", "polarity": "-", "label": "Reduces Overflow Risk"},
    ]

    loops = [
        {
            "id": "R1",
            "name": "Population Growth Loop (R1)",
            "type": "reinforcing",
            "description": "Population expansion leads to higher birth volumes, compounding municipal demographic growth.",
            "path": ["pop", "births", "pop"],
            "nodes": ["pop", "births", "pop"]
        },
        {
            "id": "B1",
            "name": "Water Stress Deterrence Loop (B1)",
            "type": "balancing",
            "description": "Demand growth elevates water stress, dampening net in-migration and stabilizing demographic pressure.",
            "path": ["pop", "water_demand", "water_stress", "migration", "pop"],
            "nodes": ["pop", "water_demand", "water_stress", "migration", "pop"]
        },
        {
            "id": "B2",
            "name": "CapEx Capacity Expansion Loop (B2)",
            "type": "balancing",
            "description": "Water stress triggers municipal infrastructure CapEx investment, expanding supply capacity to relieve stress.",
            "path": ["water_stress", "capex_investment", "water_capacity", "water_stress"],
            "nodes": ["water_stress", "capex_investment", "water_capacity", "water_stress"]
        }
    ]

    return {"nodes": nodes, "links": links, "loops": loops}


# ==========================================
# ML + SD Hybrid Blending Layer
# ==========================================

def apply_hybrid_ml_sd_blend(
    sd_timeline: List[Dict[str, Any]],
    ml_forecasts: Optional[Dict[int, Dict[str, float]]] = None,
    blend_weight_sd: float = 0.5
) -> List[Dict[str, Any]]:
    """
    Blends exogenous ML model predictions (RF, XGBoost, ARIMA) into the SD timeline points.
    """
    updated_timeline = []

    for point in sd_timeline:
        p = dict(point)
        year = p["year"]
        sd_water = float(p["water_demand_mld"])
        sd_sewer = float(p["sewer_demand_mld"])

        if ml_forecasts and year in ml_forecasts:
            ml_water = float(ml_forecasts[year].get("water_demand_mld", sd_water))
            ml_sewer = float(ml_forecasts[year].get("sewer_demand_mld", sd_sewer))
        else:
            ml_water = sd_water
            ml_sewer = sd_sewer

        p["ml_water_demand_mld"] = round(ml_water, 2)
        p["ml_sewer_demand_mld"] = round(ml_sewer, 2)

        blended_water = (blend_weight_sd * sd_water) + ((1.0 - blend_weight_sd) * ml_water)
        blended_sewer = (blend_weight_sd * sd_sewer) + ((1.0 - blend_weight_sd) * ml_sewer)

        p["hybrid_water_demand_mld"] = round(blended_water, 2)
        p["hybrid_sewer_demand_mld"] = round(blended_sewer, 2)

        p["water_demand_mld"] = round(blended_water, 2)
        p["sewer_demand_mld"] = round(blended_sewer, 2)

        updated_timeline.append(p)

    return updated_timeline


# ==========================================
# Data Provider Adapters
# ==========================================

class BaseDataProvider(ABC):
    """Abstract Data Provider for SD Engine baseline inputs."""

    @abstractmethod
    async def get_baseline_data(self, zone_id: Optional[str] = None, base_year: int = 2025) -> Dict[str, float]:
        pass


class SQLiteDataProvider(BaseDataProvider):
    """Database adapter for baseline data reading directly from Supabase / database manager."""

    def __init__(self, db_path: Optional[str] = None, db_manager: Optional[DatabaseManager] = None):
        self.db_path = db_path or settings.DB_PATH
        self.db_manager = db_manager or DatabaseManager(self.db_path)
        self._cache: Dict[Any, Dict[str, float]] = {}
        self._cache_lock = asyncio.Lock()

    def _get_connection(self):
        return self.db_manager.get_conn()

    def invalidate_cache(self):
        """Clears preloaded baseline states so fresh simulation uses updated database data."""
        self._cache.clear()
        self._cached_year = None

    async def preload_all_baselines(self, base_year: Optional[int] = None):
        """Preloads baseline data for all wards in a single bulk query (single-flight locked)."""
        if self._cache and getattr(self, "_cached_year", None) == base_year:
            return
        async with self._cache_lock:
            if self._cache and getattr(self, "_cached_year", None) == base_year:
                return
            await self._preload_all_baselines_impl(base_year)

    async def _preload_all_baselines_impl(self, base_year: Optional[int] = None):
        try:
            latest_avail_year = await self.db_manager.get_latest_available_year() if self.db_manager else 2025
            target_year = min(int(base_year), latest_avail_year) if base_year is not None else latest_avail_year
            self._cached_year = base_year
            async with self._get_connection() as conn:
                rows = await conn.fetch("""
                    SELECT y.*, w.ward_area_km2
                    FROM ward_yearly_data y
                    JOIN wards w ON y.ward_id = w.ward_id
                    WHERE y.year = $1
                """, target_year)

            tot_pop = 0.0
            tot_water_cap = 0.0
            tot_sewer_cap = 0.0
            tot_water_dem = 0.0
            tot_housing = 0.0
            tot_builtup = 0.0
            tot_comm = 0.0
            tot_ind = 0.0
            tot_inst = 0.0
            tot_area = 0.0

            for row in rows:
                res = dict(row)
                pop = float(res.get("population_total") or 10000.0)
                water_cap = float(res.get("pumping_capacity") or res.get("water_supply_mld") or 2.0)
                sewer_cap = float(res.get("sewer_demand_mld") or 1.5) * 1.05
                water_dem = float(res.get("water_demand_mld") or 1.35)
                housing = float(res.get("households_total") or (pop / 4.8))
                builtup = float(res.get("builtup_area_km2") or 1.0)
                comm = float(res.get("building_commercial_count") or 50.0)
                ind = float(res.get("building_industrial_count") or 10.0)
                inst = float(res.get("building_institutional_count") or 5.0)
                area = float(res.get("ward_area_km2") or 2.5)

                tot_pop += pop
                tot_water_cap += water_cap
                tot_sewer_cap += sewer_cap
                tot_water_dem += water_dem
                tot_housing += housing
                tot_builtup += builtup
                tot_comm += comm
                tot_ind += ind
                tot_inst += inst
                tot_area += area

                entry = {
                    "population": pop, "water_capacity": max(0.5, water_cap), "sewer_capacity": max(0.5, sewer_cap),
                    "water_demand": water_dem, "housing": housing, "builtup": builtup,
                    "commercial": comm, "industrial": ind, "institutional": inst, "area_km2": area
                }
                wid = str(res.get("ward_id"))
                wno = str(res.get("ward_no"))
                self._cache[wid] = entry
                self._cache[wno] = entry
                self._cache[f"Ward {wno}"] = entry

            citywide_entry = {
                "population": tot_pop or 394122.0,
                "water_capacity": tot_water_cap or 85.0,
                "sewer_capacity": tot_sewer_cap or 63.0,
                "water_demand": tot_water_dem or 53.2,
                "housing": tot_housing or 91656.0,
                "builtup": tot_builtup or 25.0,
                "commercial": tot_comm or 1500.0,
                "industrial": tot_ind or 400.0,
                "institutional": tot_inst or 150.0,
                "area_km2": tot_area or 160.0
            }
            self._cache["all"] = citywide_entry
            self._cache["corporation"] = citywide_entry
            self._cache["None"] = citywide_entry
            self._cache[None] = citywide_entry
        except Exception as e:
            logger.warning(f"Failed to preload SD baselines: {e}")

    async def get_baseline_data(self, zone_id: Optional[str] = None, base_year: Optional[int] = None) -> Dict[str, float]:
        if base_year is None:
            latest = await self.db_manager.get_latest_available_year() if self.db_manager else 2025
            base_year = latest
        eff_year = int(base_year)

        if not self._cache:
            await self.preload_all_baselines(eff_year)

        if not zone_id or str(zone_id).lower() in ("all", "corporation", "none", ""):
            return self._cache.get("all", self._cache.get(None, {}))

        z_str = str(zone_id).strip()
        if z_str in self._cache:
            return self._cache[z_str]

        m = re.search(r'\b(\d+)\b', z_str)
        if m and m.group(1) in self._cache:
            return self._cache[m.group(1)]

        async with self._get_connection() as conn:
            if zone_id and str(zone_id).lower() not in ("all", "corporation", "none"):
                m = re.search(r'\b(\d+)\b', str(zone_id))
                ward_no = int(m.group(1)) if m else None

                if ward_no is not None:
                    query = """
                    SELECT y.*, w.ward_area_km2
                    FROM ward_yearly_data y
                    JOIN wards w ON y.ward_id = w.ward_id
                    WHERE (y.ward_no = $1 OR y.ward_id = $2) AND y.year = $3
                    """
                    row = await conn.fetchrow(query, ward_no, str(zone_id), eff_year)
                else:
                    query = """
                    SELECT y.*, w.ward_area_km2
                    FROM ward_yearly_data y
                    JOIN wards w ON y.ward_id = w.ward_id
                    WHERE y.ward_id = $1 AND y.year = $2
                    """
                    row = await conn.fetchrow(query, str(zone_id), eff_year)

                if not row:
                    if ward_no is not None:
                        row = await conn.fetchrow("""
                        SELECT y.*, w.ward_area_km2
                        FROM ward_yearly_data y
                        JOIN wards w ON y.ward_id = w.ward_id
                        WHERE (y.ward_no = $1 OR y.ward_id = $2)
                        ORDER BY y.year DESC LIMIT 1
                        """, ward_no, str(zone_id))
                    else:
                        row = await conn.fetchrow("""
                        SELECT y.*, w.ward_area_km2
                        FROM ward_yearly_data y
                        JOIN wards w ON y.ward_id = w.ward_id
                        WHERE y.ward_id = $1
                        ORDER BY y.year DESC LIMIT 1
                        """, str(zone_id))

                if row:
                    res = dict(row)
                    pop = float(res.get("population_total") or 10000.0)
                    water_cap = float(res.get("pumping_capacity") or res.get("water_supply_mld") or 2.0)
                    sewer_cap = float(res.get("sewer_demand_mld") or 1.5) * 1.05
                    water_dem = float(res.get("water_demand_mld") or 1.35)
                    housing = float(res.get("households_total") or (pop / 4.8))
                    builtup = float(res.get("builtup_area_km2") or 1.0)
                    comm = float(res.get("building_commercial_count") or 50.0)
                    ind = float(res.get("building_industrial_count") or 10.0)
                    inst = float(res.get("building_institutional_count") or 5.0)
                    area = float(res.get("ward_area_km2") or 2.5)
                    return {
                        "population": pop, "water_capacity": max(0.5, water_cap), "sewer_capacity": max(0.5, sewer_cap),
                        "water_demand": water_dem, "housing": housing, "builtup": builtup,
                        "commercial": comm, "industrial": ind, "institutional": inst, "area_km2": area
                    }

            # Aggregated citywide query
            query = """
            SELECT
                SUM(y.population_total) as pop,
                SUM(y.households_total) as house,
                SUM(y.builtup_area_km2) as builtup,
                SUM(y.building_commercial_count) as comm,
                SUM(y.building_industrial_count) as ind,
                SUM(y.building_institutional_count) as inst,
                SUM(y.water_supply_mld) as supply_w,
                SUM(y.sewer_demand_mld) as sewer_w,
                SUM(y.water_demand_mld) as demand_w,
                SUM(w.ward_area_km2) as area
            FROM ward_yearly_data y
            JOIN wards w ON y.ward_id = w.ward_id
            WHERE y.year = $1
            """
            row = await conn.fetchrow(query, int(base_year))
            res = dict(row) if row else {}

        return {
            "population": float(res.get("pop") or 394122.0),
            "water_capacity": float(res.get("supply_w") or 85.0),
            "sewer_capacity": float(res.get("sewer_w") or 60.0) * 1.05,
            "water_demand": float(res.get("demand_w") or 53.2),
            "housing": float(res.get("house") or 91656.0),
            "builtup": float(res.get("builtup") or 25.0),
            "commercial": float(res.get("comm") or 1500.0),
            "industrial": float(res.get("ind") or 400.0),
            "institutional": float(res.get("inst") or 150.0),
            "area_km2": float(res.get("area") or 160.0),
        }


DatabaseDataProvider = SQLiteDataProvider


def _clamp_val(val: float, min_v: float, max_v: float) -> float:
    return max(min_v, min(max_v, val))


def _resolve_sd_params(
    scenario: str = "baseline",
    overrides: Optional[Dict[str, float]] = None,
) -> tuple[str, str, Dict[str, Any]]:
    scenario_key = str(scenario).lower().strip() if scenario else "baseline"
    if scenario_key not in SCENARIO_PRESETS and overrides is None:
        scenario_key = "baseline"
    preset = SCENARIO_PRESETS.get(scenario_key, SCENARIO_PRESETS["baseline"])
    params_dict = dict(preset["params"])
    if overrides:
        params_dict.update({k: v for k, v in overrides.items() if v is not None})

    params_dict["birth_rate_pct"] = _clamp_val(float(params_dict.get("birth_rate_pct", 1.6)), 0.0, 10.0)
    params_dict["death_rate_pct"] = _clamp_val(float(params_dict.get("death_rate_pct", 0.6)), 0.0, 10.0)
    params_dict["base_migration_rate_pct"] = _clamp_val(float(params_dict.get("base_migration_rate_pct", 1.0)), -5.0, 10.0)
    params_dict["target_lpcd"] = _clamp_val(float(params_dict.get("target_lpcd", 135.0)), 50.0, 300.0)
    params_dict["nrw_target_pct"] = _clamp_val(float(params_dict.get("nrw_target_pct", 20.0)), 5.0, 50.0)
    return scenario_key, preset.get("label", scenario_key), params_dict


def _simulate_single_sync(
    base_state: Dict[str, float],
    zone_id: Optional[str],
    scenario_key: str,
    scenario_label: str,
    params_dict: Dict[str, Any],
    year_start: int,
    year_end: int,
    shocks: Optional[List[Dict[str, Any]]] = None,
    exogenous_ml_baseline: Optional[Dict[int, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Pure CPU-bound single-zone System Dynamics simulation (executed off event loop)."""
    params = SDParameters(**{k: v for k, v in params_dict.items() if hasattr(SDParameters, k)})
    stock_pop = float(base_state["population"])
    stock_water_cap = float(base_state["water_capacity"])
    stock_sewer_cap = float(base_state["sewer_capacity"])
    stock_housing = float(base_state["housing"])
    stock_builtup = float(base_state["builtup"])

    perceived_water_stress = 0.0
    timeline: List[Dict[str, Any]] = []
    base_params_dict = params.to_dict()

    for year in range(year_start, year_end + 1):
        current_params = SDParameters(**base_params_dict)
        if shocks:
            for shock in shocks:
                if shock.get("year") == year:
                    param_name = shock.get("parameter")
                    if param_name and hasattr(current_params, param_name):
                        mult = float(shock.get("multiplier", 1.0))
                        delta = float(shock.get("additive_delta", 0.0))
                        cur_val = getattr(current_params, param_name)
                        setattr(current_params, param_name, (cur_val * mult) + delta)

        net_water_demand_mld = (stock_pop * current_params.target_lpcd) / 1e6
        nrw_fraction = current_params.nrw_target_pct / 100.0
        nrw_multiplier = 1.0 / max(0.01, (1.0 - nrw_fraction))
        required_bulk_supply_mld = net_water_demand_mld * nrw_multiplier

        effective_supply_cap = stock_water_cap + current_params.new_projects_mld
        shortage_deficit_mld = max(0.0, required_bulk_supply_mld - effective_supply_cap)
        water_stress_index = max(0.0, shortage_deficit_mld / max(0.01, required_bulk_supply_mld))

        alpha_perceive = 1.0 / max(1.0, current_params.perception_delay_years)
        perceived_water_stress += alpha_perceive * (water_stress_index - perceived_water_stress)

        gross_sewage_generation_mld = max(0.01, required_bulk_supply_mld * CPHEEO_SEWER_FACTOR)
        sewered_wastewater_mld = gross_sewage_generation_mld * current_params.sewer_coverage_fraction
        reusable_water_mld = min(current_params.water_reuse_mld, sewered_wastewater_mld)
        sewer_stress_index = max(0.0, (sewered_wastewater_mld - stock_sewer_cap) / max(0.01, sewered_wastewater_mld))

        births = stock_pop * (current_params.birth_rate_pct / 100.0)
        deaths = stock_pop * (current_params.death_rate_pct / 100.0)

        stress_deterrence = max(0.0, 1.0 - current_params.stress_sensitivity * perceived_water_stress)
        migration = stock_pop * (current_params.base_migration_rate_pct / 100.0) * stress_deterrence

        net_pop_flow = births - deaths + migration

        water_capex_flow = (
            current_params.investment_aggressiveness * max(0.0, required_bulk_supply_mld - stock_water_cap)
            / max(1.0, current_params.construction_delay_years)
        )
        water_depr_flow = stock_water_cap * (current_params.capacity_depreciation_pct / 100.0)

        sewer_capex_flow = (
            current_params.investment_aggressiveness * max(0.0, sewered_wastewater_mld - stock_sewer_cap)
            / max(1.0, current_params.sewer_adjustment_years)
        )
        sewer_depr_flow = stock_sewer_cap * (current_params.capacity_depreciation_pct / 100.0)

        timeline.append({
            "year": year,
            "population": round(stock_pop, 0),
            "water_demand_mld": round(net_water_demand_mld, 3),
            "net_water_demand_mld": round(net_water_demand_mld, 3),
            "required_supply_mld": round(required_bulk_supply_mld, 3),
            "required_supply": round(required_bulk_supply_mld, 3),
            "water_capacity_mld": round(stock_water_cap, 3),
            "water_stress_index": round(water_stress_index, 3),
            "shortage_deficit_mld": round(shortage_deficit_mld, 3),
            "sewer_demand_mld": round(gross_sewage_generation_mld, 3),
            "gross_sewage_generation_mld": round(gross_sewage_generation_mld, 3),
            "sewered_wastewater_mld": round(sewered_wastewater_mld, 3),
            "reusable_water_mld": round(reusable_water_mld, 3),
            "sewer_capacity_mld": round(stock_sewer_cap, 3),
            "sewer_stress_index": round(sewer_stress_index, 3),
            "builtup_area_km2": round(stock_builtup, 2),
            "housing_stock": round(stock_housing, 1),
            "net_migration": round(migration, 0),
            "migration_multiplier": round(stress_deterrence, 3),
        })

        stock_pop = max(100.0, stock_pop + net_pop_flow)
        stock_water_cap = max(0.1, stock_water_cap + water_capex_flow - water_depr_flow)
        stock_sewer_cap = max(0.1, stock_sewer_cap + sewer_capex_flow - sewer_depr_flow)

        stock_builtup += (stock_builtup * (current_params.builtup_growth_pct / 100.0))
        stock_housing += (stock_housing * (current_params.residential_growth_pct / 100.0))

    blended_timeline = apply_hybrid_ml_sd_blend(timeline, exogenous_ml_baseline)

    init_pt = blended_timeline[0]
    final_pt = blended_timeline[-1]

    kpis = {
        "start_year": year_start,
        "end_year": year_end,
        "horizon_years": year_end - year_start,
        "population_start": init_pt["population"],
        "population_end": final_pt["population"],
        "population_growth_pct": round(((final_pt["population"] - init_pt["population"]) / init_pt["population"]) * 100, 1),
        "water_demand_start_mld": init_pt["water_demand_mld"],
        "water_demand_end_mld": final_pt["water_demand_mld"],
        "water_demand_growth_pct": round(((final_pt["water_demand_mld"] - init_pt["water_demand_mld"]) / max(0.01, init_pt["water_demand_mld"])) * 100, 1),
        "sewer_demand_start_mld": init_pt["sewer_demand_mld"],
        "sewer_demand_end_mld": final_pt["sewer_demand_mld"],
        "peak_water_stress_index": round(max(pt["water_stress_index"] for pt in blended_timeline), 3),
    }

    return {
        "zone_id": zone_id,
        "scenario": scenario_key,
        "scenario_label": scenario_label,
        "timeline": blended_timeline,
        "kpis": kpis,
        "monte_carlo": None,
    }


def _run_sd_monte_carlo_sync(
    base_state: Dict[str, float],
    zone_id: Optional[str],
    scenario_key: str,
    scenario_label: str,
    base_params_dict: Dict[str, Any],
    year_start: int,
    year_end: int,
    N: int = 50,
    exogenous_ml_baseline: Optional[Dict[int, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Runs N Monte Carlo SD trials synchronously inside a worker thread."""
    final_water = []
    final_sewer = []
    final_pop = []

    for _ in range(N):
        trial_params = dict(base_params_dict)
        trial_params["base_migration_rate_pct"] = _clamp_val(random.gauss(1.0, 0.4), -5.0, 10.0)
        trial_params["target_lpcd"] = _clamp_val(random.gauss(135.0, 10.0), 50.0, 300.0)
        trial_params["nrw_target_pct"] = _clamp_val(random.gauss(20.0, 3.0), 5.0, 50.0)

        res = _simulate_single_sync(
            base_state=base_state,
            zone_id=zone_id,
            scenario_key=scenario_key,
            scenario_label=scenario_label,
            params_dict=trial_params,
            year_start=year_start,
            year_end=year_end,
            exogenous_ml_baseline=exogenous_ml_baseline,
        )
        last = res["timeline"][-1]
        final_water.append(last["water_demand_mld"])
        final_sewer.append(last["sewer_demand_mld"])
        final_pop.append(last["population"])

    return {
        "trials": N,
        "water_demand_mld_p10": float(np.percentile(final_water, 10)),
        "water_demand_mld_p50": float(np.percentile(final_water, 50)),
        "water_demand_mld_p90": float(np.percentile(final_water, 90)),
        "sewer_demand_mld_p50": float(np.percentile(final_sewer, 50)),
        "population_p50": float(np.percentile(final_pop, 50)),
    }


def _translate_ward_overrides(scenario_overrides: Dict[str, float]) -> Dict[str, float]:
    overrides: Dict[str, float] = {}
    if "pop_growth_multiplier" in scenario_overrides:
        mult = float(scenario_overrides["pop_growth_multiplier"])
        overrides["base_migration_rate_pct"] = 1.0 * mult
    if "lpcd" in scenario_overrides:
        overrides["target_lpcd"] = float(scenario_overrides["lpcd"])
    if "nrw" in scenario_overrides:
        nrw_val = float(scenario_overrides["nrw"])
        overrides["nrw_target_pct"] = nrw_val * 100.0 if nrw_val <= 1.0 else nrw_val
    if "water_reuse" in scenario_overrides:
        overrides["water_reuse_mld"] = float(scenario_overrides["water_reuse"])
    for k, v in scenario_overrides.items():
        if hasattr(SDParameters, k):
            overrides[k] = float(v)
    return overrides


def _simulate_ward_sd_sync(
    ward_identifier: Any,
    base_state: Dict[str, float],
    years: List[int],
    overrides: Dict[str, float],
    exogenous_ml_baseline: Optional[Dict[int, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    year_start = min(years)
    year_end = max(years)
    s_key, s_label, params_dict = _resolve_sd_params("baseline", overrides)
    sim_output = _simulate_single_sync(
        base_state=base_state,
        zone_id=str(ward_identifier),
        scenario_key=s_key,
        scenario_label=s_label,
        params_dict=params_dict,
        year_start=year_start,
        year_end=year_end,
        exogenous_ml_baseline=exogenous_ml_baseline,
    )
    timeline = sim_output["timeline"]
    m = re.search(r'\b(\d+)\b', str(ward_identifier))
    ward_no = int(m.group(1)) if m else 1
    years_set = set(years)

    formatted_results = []
    for pt in timeline:
        if pt["year"] in years_set:
            total_dem = pt.get("net_water_demand_mld", pt.get("water_demand_mld", 1.0))
            req_sup = pt.get("required_supply_mld", pt.get("required_supply", total_dem / max(0.01, (1.0 - (overrides.get("nrw_target_pct", 20.0) / 100.0)))))
            avail_sup = min(req_sup, pt["water_capacity_mld"])
            shortage = max(0.0, req_sup - avail_sup)
            gross_sewage = pt.get("gross_sewage_generation_mld", pt.get("sewer_demand_mld", req_sup * CPHEEO_SEWER_FACTOR))
            sewered_flow = pt.get("sewered_wastewater_mld", gross_sewage * 0.92)
            reusable = pt.get("reusable_water_mld", overrides.get("water_reuse_mld", 0.0))
            nrw_pct = overrides.get("nrw_target_pct", 20.0)

            formatted_results.append({
                "ward_id": str(ward_identifier),
                "ward_no": ward_no,
                "year": pt["year"],
                "population_stock": round(pt["population"], 1),
                "housing_stock": round(pt.get("housing_stock", pt["population"] / 4.8), 1),
                "pipeline_stock": round(pt.get("water_capacity_mld", 5.0) * 2.5, 2),
                "total_demand": round(total_dem, 3),
                "required_supply": round(req_sup, 3),
                "available_supply": round(avail_sup, 3),
                "shortage_deficit": round(shortage, 3),
                "water_reuse": round(reusable, 3),
                "nrw": nrw_pct / 100.0,
                "migration_multiplier": round(pt.get("migration_multiplier", 1.0), 3),
                "water_stress_index": round(pt.get("water_stress_index", 0.0), 3),
                "builtup_area_km2": round(pt.get("builtup_area_km2", 1.0), 2),
                "sewage_generation": round(gross_sewage, 3),
                "sewered_flow": round(sewered_flow, 3),
                "reusable_water": round(reusable, 3)
            })
    return formatted_results


def _simulate_all_wards_sync(
    ward_entries: List[tuple],
    years: List[int],
    scenario_overrides: Dict[str, float],
    exogenous_ml_baselines_by_ward: Optional[Dict[str, Dict[int, Dict[str, float]]]] = None,
) -> List[Dict[str, Any]]:
    overrides = _translate_ward_overrides(scenario_overrides)
    all_results: List[Dict[str, Any]] = []
    for ward_id, base_state in ward_entries:
        ml_base = exogenous_ml_baselines_by_ward.get(ward_id) if exogenous_ml_baselines_by_ward else None
        all_results.extend(_simulate_ward_sd_sync(ward_id, base_state, years, overrides, exogenous_ml_baseline=ml_base))
    return all_results


# ==========================================
# Authoritative System Dynamics Simulation Engine
# ==========================================

class SystemDynamicsEngine:
    """
    Discrete-time System Dynamics Stock-and-Flow Simulation Engine
    integrated with ML Baseline projections and municipal data providers.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        data_provider: Optional[BaseDataProvider] = None,
        base_params: Optional[Dict[str, float]] = None,
        db_manager: Optional[DatabaseManager] = None
    ):
        self.db_path = db_path or settings.DB_PATH
        self.db_manager = db_manager or DatabaseManager(self.db_path)
        if data_provider:
            self.data_provider = data_provider
        else:
            self.data_provider = SQLiteDataProvider(db_path=self.db_path, db_manager=self.db_manager)

        self.params = base_params or {
            "birth_rate": 0.016,
            "death_rate": 0.006,
            "base_migration_rate": 0.010,
            "base_nrw": 0.20,
            "lpcd_standard": 135.0,
            "cost_per_km_pipeline": 15.0,
            "base_municipal_budget": 5.0
        }

    def invalidate_cache(self):
        """Clears preloaded baseline states so fresh simulation uses updated database data."""
        if hasattr(self, "data_provider") and hasattr(self.data_provider, "invalidate_cache"):
            self.data_provider.invalidate_cache()
        elif hasattr(self, "data_provider") and hasattr(self.data_provider, "_cache"):
            self.data_provider._cache.clear()
            if hasattr(self.data_provider, "_cached_year"):
                self.data_provider._cached_year = None

    async def simulate(
        self,
        zone_id: Optional[str] = None,
        scenario: str = "baseline",
        overrides: Optional[Dict[str, float]] = None,
        year_start: int = 2025,
        year_end: int = 2040,
        run_monte_carlo: bool = False,
        shocks: Optional[List[Dict[str, Any]]] = None,
        exogenous_ml_baseline: Optional[Dict[int, Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes a multi-year discrete stock-and-flow simulation across the 7 stocks off the event loop.
        """
        try:
            scenario_key, scenario_label, params_dict = _resolve_sd_params(scenario, overrides)
            base_state = await self.data_provider.get_baseline_data(zone_id, year_start)

            result = await asyncio.to_thread(
                _simulate_single_sync,
                base_state,
                zone_id,
                scenario_key,
                scenario_label,
                params_dict,
                year_start,
                year_end,
                shocks,
                exogenous_ml_baseline,
            )

            if run_monte_carlo:
                result["monte_carlo"] = await asyncio.to_thread(
                    _run_sd_monte_carlo_sync,
                    base_state,
                    zone_id,
                    scenario_key,
                    scenario_label,
                    params_dict,
                    year_start,
                    year_end,
                    50,
                    exogenous_ml_baseline,
                )

            return result
        except Exception as e:
            logger.error(f"System dynamics simulation failed for zone {zone_id}: {e}", exc_info=True)
            raise

    async def simulate_ward_sd(
        self,
        ward_identifier: Any,
        years: List[int],
        scenario_overrides: Dict[str, float],
        exogenous_ml_baseline: Optional[Dict[int, Dict[str, float]]] = None
    ) -> List[Dict[str, Any]]:
        """Runs the System Dynamics simulation recursively for a single ward off the event loop."""
        if not years:
            years = await self.db_manager.get_simulation_years()
        overrides = _translate_ward_overrides(scenario_overrides)
        base_state = await self.data_provider.get_baseline_data(str(ward_identifier), min(years))
        return await asyncio.to_thread(
            _simulate_ward_sd_sync,
            ward_identifier,
            base_state,
            years,
            overrides,
            exogenous_ml_baseline,
        )

    async def run_sd_simulation_for_all_wards(
        self,
        scenario_overrides: Dict[str, float],
        exogenous_ml_baselines_by_ward: Optional[Dict[str, Dict[int, Dict[str, float]]]] = None
    ) -> List[Dict[str, Any]]:
        """Runs SD simulation across all 64 wards in a single thread-offloaded batch."""
        async with self.db_manager.get_conn() as conn:
            wards = [dict(r) for r in await conn.fetch("SELECT * FROM wards ORDER BY ward_no")]

        years = await self.db_manager.get_simulation_years()
        base_yr = await self.db_manager.get_latest_available_year()
        if hasattr(self.data_provider, "preload_all_baselines"):
            await self.data_provider.preload_all_baselines(base_yr)

        ward_entries: List[tuple] = []
        for w in wards:
            ward_id = w['ward_id'] if 'ward_id' in w.keys() else str(w['ward_no'])
            base_state = await self.data_provider.get_baseline_data(ward_id, base_yr)
            ward_entries.append((ward_id, base_state))

        return await asyncio.to_thread(
            _simulate_all_wards_sync,
            ward_entries,
            years,
            scenario_overrides,
            exogenous_ml_baselines_by_ward,
        )
