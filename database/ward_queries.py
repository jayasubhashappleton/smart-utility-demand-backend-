"""
Ward Domain Queries (Async asyncpg + TTL Cache)
Handles ward spatial metadata, historical time series, and land cover analytics.
"""
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from fastapi import HTTPException
from core.config import settings

_WARD_CACHE_TTL = 60.0  # seconds
_MAX_WARD_CACHE_SIZE = 500
_ward_cache: Dict[str, Tuple[float, Any]] = {}


def invalidate_ward_cache():
    """Clears the ward domain TTL cache."""
    _ward_cache.clear()


def _cache_get(key: str) -> Optional[Any]:
    entry = _ward_cache.get(key)
    if entry is None:
        return None
    ts, val = entry
    if (time.monotonic() - ts) > _WARD_CACHE_TTL:
        _ward_cache.pop(key, None)
        return None
    return val


def _cache_set(key: str, val: Any):
    if len(_ward_cache) >= _MAX_WARD_CACHE_SIZE:
        _ward_cache.pop(next(iter(_ward_cache)), None)
    _ward_cache[key] = (time.monotonic(), val)


class WardQueriesMixin:
    """
    Async query methods related to ward metadata, boundaries, and historical parameters.
    Expects self.get_conn() to be provided by the host class.
    """

    async def validate_location_hierarchy(
        self,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None,
        ward_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validates location hierarchy (state -> district -> municipality -> ward) progressively against database.
        Raises descriptive HTTPException(404) if any level is missing or invalid.
        """
        async with self.get_conn() as conn:
            # 1. Validate State
            if state:
                state_exists = await conn.fetchval(
                    "SELECT 1 FROM wards WHERE LOWER(state) = LOWER($1) LIMIT 1;", state
                )
                if not state_exists:
                    avail_states = [r["state"] for r in await conn.fetch("SELECT DISTINCT state FROM wards ORDER BY state;")]
                    raise HTTPException(
                        status_code=404,
                        detail=f"State '{state}' not found in database. Available states: {avail_states}"
                    )

            # 2. Validate District in State
            if state and district:
                dist_exists = await conn.fetchval(
                    "SELECT 1 FROM wards WHERE LOWER(state) = LOWER($1) AND LOWER(district) = LOWER($2) LIMIT 1;",
                    state, district
                )
                if not dist_exists:
                    avail_dists = [
                        r["district"] for r in await conn.fetch(
                            "SELECT DISTINCT district FROM wards WHERE LOWER(state) = LOWER($1) ORDER BY district;", state
                        )
                    ]
                    raise HTTPException(
                        status_code=404,
                        detail=f"District '{district}' not found in state '{state}'. Available districts: {avail_dists}"
                    )

            # 3. Validate Municipality in District
            if state and district and municipality:
                muni_exists = await conn.fetchval(
                    """
                    SELECT 1 FROM wards 
                    WHERE LOWER(state) = LOWER($1) AND LOWER(district) = LOWER($2) AND LOWER(municipality) = LOWER($3)
                    LIMIT 1;
                    """,
                    state, district, municipality
                )
                if not muni_exists:
                    avail_munis = [
                        r["municipality"] for r in await conn.fetch(
                            """
                            SELECT DISTINCT municipality FROM wards 
                            WHERE LOWER(state) = LOWER($1) AND LOWER(district) = LOWER($2) 
                            ORDER BY municipality;
                            """,
                            state, district
                        )
                    ]
                    raise HTTPException(
                        status_code=404,
                        detail=f"Municipality '{municipality}' not found in district '{district}', state '{state}'. Available municipalities: {avail_munis}"
                    )

            # 4. Validate Ward in Municipality
            if ward_id and str(ward_id).lower() not in ("all", "allwards", "all_wards", "corporation"):
                digits = re.findall(r'\d+', str(ward_id))
                ward_no = int(digits[0]) if digits else None

                conditions = ["(w.ward_id = $1 OR w.ward_no = $2 OR LOWER(w.ward_id) = LOWER($1) OR LOWER(w.ward_name) = LOWER($1))"]
                params = [str(ward_id), ward_no]

                if state:
                    params.append(state)
                    conditions.append(f"LOWER(w.state) = LOWER(${len(params)})")
                if district:
                    params.append(district)
                    conditions.append(f"LOWER(w.district) = LOWER(${len(params)})")
                if municipality:
                    params.append(municipality)
                    conditions.append(f"LOWER(w.municipality) = LOWER(${len(params)})")

                where_clause = " AND ".join(conditions)
                ward_row = await conn.fetchrow(f"SELECT w.ward_id, w.ward_no, w.ward_name FROM wards w WHERE {where_clause} LIMIT 1;", *params)
                if not ward_row:
                    msg = f"Ward '{ward_id}' not found in municipality '{municipality}'. Please verify the ward number or name." if municipality else f"Ward '{ward_id}' not found in database. Please verify the ward number or name."
                    raise HTTPException(
                        status_code=404,
                        detail=msg
                    )
                return dict(ward_row)

            return {"valid": True}

    async def get_latest_available_year(self) -> int:
        """Returns the maximum available historical year in ward_yearly_data table."""
        cached = _cache_get("latest_year")
        if cached is not None:
            return cached
        try:
            async with self.get_conn() as conn:
                row = await conn.fetchrow("SELECT MAX(year) as max_year FROM ward_yearly_data")
                val = int(row["max_year"]) if row and row["max_year"] is not None else 2025
                _cache_set("latest_year", val)
                return val
        except Exception:
            return 2025

    async def get_simulation_years(self) -> List[int]:
        """
        Dynamically calculates the simulation horizon starting strictly at (latest_db_year + 1).
        Protected by 60s in-memory TTL micro-cache to eliminate redundant DB roundtrips.
        Protected by defensive floor fallback (2025) if table is empty or offline.
        """
        cache_key = "simulation_years"
        cached = _cache_get(cache_key)
        if cached is not None:
            return list(cached)

        latest_year = await self.get_latest_available_year()
        if not latest_year or latest_year < 2017:
            latest_year = 2025

        start_year = latest_year + 1
        horizon = getattr(settings, "SIMULATION_HORIZON_YEARS", 15)
        end_year = start_year + horizon

        years = list(range(start_year, end_year))
        _cache_set(cache_key, years)
        return years

    async def get_available_years(self) -> List[int]:
        """Returns sorted list of distinct years available in ward_yearly_data."""
        cached = _cache_get("available_years")
        if cached is not None:
            return list(cached)
        try:
            async with self.get_conn() as conn:
                rows = await conn.fetch("SELECT DISTINCT year FROM ward_yearly_data ORDER BY year ASC")
                years = [int(r["year"]) for r in rows if r["year"] is not None]
                res = years if years else [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
                _cache_set("available_years", res)
                return list(res)
        except Exception:
            return [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    async def get_ward_features(
        self,
        ward_id: Optional[str] = None,
        year: Optional[int] = None,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Query ward-level yearly parameters filtered by hierarchy.
        Uses short-lived async TTL cache for heavy ward_yearly_data reads.
        """
        cache_key = f"ward_features:{state}:{district}:{municipality}:{ward_id}:{year}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return [dict(r) for r in cached]

        conditions = ["1=1"]
        params = []
        if state:
            params.append(state)
            conditions.append(f"LOWER(y.state) = LOWER(${len(params)})")
        if district:
            params.append(district)
            conditions.append(f"LOWER(y.district) = LOWER(${len(params)})")
        if municipality:
            params.append(municipality)
            conditions.append(f"LOWER(y.municipality) = LOWER(${len(params)})")
        if ward_id and ward_id.lower() not in ("all", "allwards", "all_wards", "corporation"):
            params.append(ward_id)
            conditions.append(f"y.ward_id = ${len(params)}")
        if year:
            params.append(int(year))
            conditions.append(f"y.year = ${len(params)}")

        query = f"""
        SELECT w.ward_no, w.ward_name, y.*
        FROM ward_yearly_data y
        JOIN wards w ON y.state = w.state AND y.district = w.district AND y.municipality = w.municipality AND y.ward_id = w.ward_id
        WHERE {' AND '.join(conditions)}
        ORDER BY y.year ASC, w.ward_no ASC;
        """

        async with self.get_conn() as conn:
            rows = await conn.fetch(query, *params)

        if rows:
            res = [dict(row) for row in rows]
            _cache_set(cache_key, res)
            return [dict(r) for r in res]

        latest_hist_year = await self.get_latest_available_year()
        if year and int(year) > latest_hist_year:
            f_map = {}
            provider = getattr(self, "_forecast_provider", None)
            sim_years = await self.get_simulation_years()
            if provider is not None and sim_years[0] <= int(year) <= sim_years[-1]:
                live_rows = await provider.predict_live(ward_id=ward_id or "all", year_start=int(year), year_end=int(year))
                f_map = {r['ward_id']: r for r in live_rows}

            base_conds = ["y.year = $1"]
            base_params = [latest_hist_year]
            if state:
                base_params.append(state)
                base_conds.append(f"LOWER(y.state) = LOWER(${len(base_params)})")
            if district:
                base_params.append(district)
                base_conds.append(f"LOWER(y.district) = LOWER(${len(base_params)})")
            if municipality:
                base_params.append(municipality)
                base_conds.append(f"LOWER(y.municipality) = LOWER(${len(base_params)})")
            if ward_id and ward_id.lower() not in ("all", "allwards", "all_wards", "corporation"):
                base_params.append(ward_id)
                base_conds.append(f"y.ward_id = ${len(base_params)}")

            base_query = f"""
            SELECT w.ward_no, w.ward_name, y.*
            FROM ward_yearly_data y
            JOIN wards w ON y.state = w.state AND y.district = w.district AND y.municipality = w.municipality AND y.ward_id = w.ward_id
            WHERE {' AND '.join(base_conds)}
            ORDER BY w.ward_no ASC;
            """

            async with self.get_conn() as conn:
                base_rows = await conn.fetch(base_query, *base_params)

            blended = []
            for r in base_rows:
                d = dict(r)
                d['year'] = int(year)
                wid = d['ward_id']
                if wid in f_map:
                    f = f_map[wid]
                    for k in (
                        'water_demand_mld', 'sewer_demand_mld', 'population_total',
                        'households_total', 'builtup_area_km2', 'builtup_percentage',
                        'water_connections', 'water_pipeline_length_km',
                        'sewer_connections', 'sewer_pipeline_length_km',
                        'sewer_coverage_percentage', 'per_capita_water_demand_lpcd'
                    ):
                        if f.get(k) is not None:
                            d[k] = f[k]
                blended.append(d)
            _cache_set(cache_key, blended)
            return [dict(r) for r in blended]

        return []

    async def get_temporal_changes(
        self,
        period: Optional[str] = None,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get urban land cover change details for a specific period filtered by location.
        """
        cache_key = f"temporal_changes:{state}:{district}:{municipality}:{period}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return [dict(r) for r in cached]

        start_year = 2017
        end_year = await self.get_latest_available_year()
        if period and "_to_" in period:
            try:
                parts = period.split("_to_")
                start_year = int(parts[0])
                end_year = int(parts[1])
            except ValueError:
                pass

        conds = ["1=1"]
        params = [start_year, end_year]
        if state:
            params.append(state)
            conds.append(f"LOWER(w.state) = LOWER(${len(params)})")
        if district:
            params.append(district)
            conds.append(f"LOWER(w.district) = LOWER(${len(params)})")
        if municipality:
            params.append(municipality)
            conds.append(f"LOWER(w.municipality) = LOWER(${len(params)})")

        query = f"""
        SELECT
            w.ward_id, w.ward_no, w.ward_name,
            y1.builtup_percentage as start_builtup_pct,
            y2.builtup_percentage as end_builtup_pct,
            y1.builtup_area_km2 as start_builtup_area,
            y2.builtup_area_km2 as end_builtup_area,
            (y2.builtup_area_km2 - y1.builtup_area_km2) as builtup_growth_km2
        FROM wards w
        JOIN ward_yearly_data y1 ON w.state = y1.state AND w.district = y1.district AND w.municipality = y1.municipality AND w.ward_id = y1.ward_id AND y1.year = $1
        JOIN ward_yearly_data y2 ON w.state = y2.state AND w.district = y2.district AND w.municipality = y2.municipality AND w.ward_id = y2.ward_id AND y2.year = $2
        WHERE {' AND '.join(conds)}
        ORDER BY w.ward_no ASC;
        """

        async with self.get_conn() as conn:
            rows = await conn.fetch(query, *params)
            res = []
            for row in rows:
                r = dict(row)
                s_b = float(r.get("start_builtup_pct") or 0.0)
                e_b = float(r.get("end_builtup_pct") or 0.0)
                growth_km2 = float(r.get("builtup_growth_km2") or 0.0)
                r["start_veg_pct"] = round(max(0.0, 100.0 - s_b), 2)
                r["end_veg_pct"] = round(max(0.0, 100.0 - e_b), 2)
                r["start_water_pct"] = 0.0
                r["end_water_pct"] = 0.0
                r["vegetation_loss_km2"] = round(max(0.0, growth_km2), 4)
                res.append(r)
            _cache_set(cache_key, res)
            return [dict(r) for r in res]

    async def get_geoai_landcover(
        self,
        year: Optional[int] = None,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Legacy alias for urban land cover change details."""
        return await self.get_temporal_changes(state=state, district=district, municipality=municipality)

    async def get_all_wards(
        self,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None,
        ward_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve basic metadata for wards scoped to the requested hierarchy and optional ward.
        """
        cache_key = f"all_wards:{state}:{district}:{municipality}:{ward_id}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return [dict(r) for r in cached]

        conds = ["1=1"]
        params = []
        if state:
            params.append(state)
            conds.append(f"LOWER(state) = LOWER(${len(params)})")
        if district:
            params.append(district)
            conds.append(f"LOWER(district) = LOWER(${len(params)})")
        if municipality:
            params.append(municipality)
            conds.append(f"LOWER(municipality) = LOWER(${len(params)})")
        if ward_id and str(ward_id).lower() not in ("all", "allwards", "all_wards", "corporation"):
            digits = re.findall(r'\d+', str(ward_id))
            ward_no = int(digits[0]) if digits else None
            p_idx = len(params) + 1
            params.append(str(ward_id))
            if ward_no is not None:
                p_no_idx = len(params) + 1
                params.append(ward_no)
                conds.append(f"(ward_id = ${p_idx} OR ward_no = ${p_no_idx} OR LOWER(ward_id) = LOWER(${p_idx}) OR LOWER(ward_name) = LOWER(${p_idx}))")
            else:
                conds.append(f"(ward_id = ${p_idx} OR LOWER(ward_id) = LOWER(${p_idx}) OR LOWER(ward_name) = LOWER(${p_idx}))")

        query = f"SELECT * FROM wards WHERE {' AND '.join(conds)} ORDER BY ward_no ASC"
        async with self.get_conn() as conn:
            rows = await conn.fetch(query, *params)
            res = [dict(row) for row in rows]
            _cache_set(cache_key, res)
            return [dict(r) for r in res]

    async def get_ward_by_id(
        self,
        ward_id: str,
        year: Optional[int] = None,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve details of a single ward within a specific city directly from database.
        """
        target_year = int(year) if year is not None else await self.get_latest_available_year()

        cache_key = f"ward_by_id:{state}:{district}:{municipality}:{ward_id}:{target_year}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return dict(cached)

        digits = re.findall(r'\d+', str(ward_id))
        ward_no = int(digits[0]) if digits else None

        conds = [
            "(w.ward_id = $1 OR w.ward_no = $2 OR LOWER(w.ward_id) = LOWER($1))",
            "y.year = $3",
            "w.state = y.state",
            "w.district = y.district",
            "w.municipality = y.municipality",
            "w.ward_id = y.ward_id"
        ]
        params = [str(ward_id), ward_no, target_year]

        if state:
            params.append(state)
            conds.append(f"LOWER(w.state) = LOWER(${len(params)})")
        if district:
            params.append(district)
            conds.append(f"LOWER(w.district) = LOWER(${len(params)})")
        if municipality:
            params.append(municipality)
            conds.append(f"LOWER(w.municipality) = LOWER(${len(params)})")

        query = f"""
        SELECT w.ward_no, w.ward_name, w.latitude, w.longitude, w.ward_area_km2, y.*
        FROM wards w
        JOIN ward_yearly_data y ON w.state = y.state AND w.district = y.district AND w.municipality = y.municipality AND w.ward_id = y.ward_id
        WHERE {' AND '.join(conds)}
        LIMIT 1;
        """
        async with self.get_conn() as conn:
            row = await conn.fetchrow(query, *params)

        if not row:
            return None

        res = dict(row)
        _cache_set(cache_key, res)
        return dict(res)

    async def get_ward_history(
        self,
        ward_id: Optional[str] = None,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve historical time series for a ward or citywide within a specific municipality.
        """
        cache_key = f"ward_history:{state}:{district}:{municipality}:{ward_id}"
        cached = _cache_get(cache_key)
        if cached is not None:
            return [dict(r) for r in cached]

        is_all = ward_id in ("all", "corporation", "ALL", "CORPORATION", None, "")

        filter_conds = ["1=1"]
        params = []
        if state:
            params.append(state)
            filter_conds.append(f"LOWER(y.state) = LOWER(${len(params)})")
        if district:
            params.append(district)
            filter_conds.append(f"LOWER(y.district) = LOWER(${len(params)})")
        if municipality:
            params.append(municipality)
            filter_conds.append(f"LOWER(y.municipality) = LOWER(${len(params)})")

        async with self.get_conn() as conn:
            if is_all:
                query = f"""
                SELECT
                    y.year,
                    SUM(y.water_supply_mld) as water_supply_mld,
                    SUM(y.water_demand_mld) as water_demand_mld,
                    SUM(y.sewer_demand_mld) as sewer_demand_mld,
                    SUM(y.population_total) as population_total,
                    SUM(y.households_total) as households_total,
                    SUM(y.water_connections) as water_connections,
                    SUM(y.builtup_area_km2) as builtup_area_km2,
                    ROUND(AVG(LEAST(100.0, (y.sewer_connections / NULLIF(y.households_total, 0.0)) * 100.0))::numeric, 1) as sewer_coverage_percentage,
                    AVG(y.builtup_percentage) as builtup_percentage
                FROM ward_yearly_data y
                WHERE {' AND '.join(filter_conds)}
                GROUP BY y.year
                ORDER BY y.year ASC;
                """
                rows = await conn.fetch(query, *params)
            else:
                digits = re.findall(r'\d+', str(ward_id))
                ward_no = int(digits[0]) if digits else None

                params.extend([str(ward_id), ward_no])
                p_wid = len(params) - 1
                p_wno = len(params)
                filter_conds.append(f"(y.ward_id = ${p_wid} OR w.ward_no = ${p_wno} OR LOWER(y.ward_id) = LOWER(${p_wid}))")

                query = f"""
                SELECT y.*
                FROM ward_yearly_data y
                JOIN wards w ON y.state = w.state AND y.district = w.district AND y.municipality = w.municipality AND y.ward_id = w.ward_id
                WHERE {' AND '.join(filter_conds)}
                ORDER BY y.year ASC;
                """
                rows = await conn.fetch(query, *params)
            res = []
            for row in rows:
                d = dict(row)
                if "sewer_coverage_percentage" not in d or d["sewer_coverage_percentage"] is None:
                    hh = float(d.get("households_total") or 1.0)
                    sc = float(d.get("sewer_connections") or 0.0)
                    d["sewer_coverage_percentage"] = min(100.0, round((sc / max(1.0, hh)) * 100.0, 1))
                res.append(d)
            _cache_set(cache_key, res)
            return [dict(r) for r in res]
