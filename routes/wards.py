# This module handles endpoints relating to ward geography, boundaries, history, land cover, storm drainage, and climate/weather:

import asyncio
from fastapi import APIRouter, HTTPException, Query, Depends
from typing import Optional, List
from core.config import settings
from routes.deps import db_manager, gis_engine
from schemas.api_models import LandCoverItem, WeatherResponse, LocationHierarchyFilter, TemporalLocationHierarchyFilter

router = APIRouter(tags=["Wards & Spatial"])


@router.get("/api/years")
async def get_years_metadata():
    """Retrieve available historical years in the database and forecast horizon."""
    available_years, latest_year = await asyncio.gather(
        db_manager.get_available_years(),
        db_manager.get_latest_available_year(),
    )
    forecast_start = latest_year + 1
    horizon = getattr(settings, "SIMULATION_HORIZON_YEARS")
    forecast_end = latest_year + horizon
    return {
        "available_years": available_years,
        "latest_year": latest_year,
        "forecast_start_year": forecast_start,
        "forecast_end_year": forecast_end
    }


@router.get("/api/wards")
async def get_wards(params: LocationHierarchyFilter = Depends()):
    """Retrieve basic attributes and centroids for wards, filtered by location hierarchy and optional ward."""
    if params.state or params.district or params.municipality or params.ward_id:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality,
            ward_id=params.ward_id
        )
    return await db_manager.get_all_wards(
        state=params.state,
        district=params.district,
        municipality=params.municipality,
        ward_id=params.ward_id
    )


@router.get("/api/wards/{ward_id}")
async def get_ward_details(ward_id: str, params: TemporalLocationHierarchyFilter = Depends()):
    """Retrieve full demographics, land cover, and utility logs for a single ward directly from database."""
    target_ward = ward_id or params.ward_id
    if params.state or params.district or params.municipality or target_ward:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality,
            ward_id=target_ward
        )

    details = await db_manager.get_ward_by_id(
        ward_id=target_ward,
        year=params.year,
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )
    if not details:
        msg = f"Ward '{target_ward}' not found in database for year {params.year}" if params.year else f"Ward '{target_ward}' not found in database"
        raise HTTPException(status_code=404, detail=msg)
    return details


@router.get("/api/wards/{ward_id}/history")
async def get_ward_history(ward_id: str, params: LocationHierarchyFilter = Depends()):
    """Retrieve the historical time series (2016-2025) for a ward."""
    target_ward = ward_id or params.ward_id
    if params.state or params.district or params.municipality or target_ward:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality,
            ward_id=target_ward
        )

    history = await db_manager.get_ward_history(
        ward_id=target_ward,
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )
    if not history:
        raise HTTPException(status_code=404, detail=f"No history found for ward '{target_ward}'")
    return history


@router.get("/api/drainage")
async def get_drainage(params: TemporalLocationHierarchyFilter = Depends()):
    """Retrieve storm-water drainage lengths, density, coverage, and high-risk wards."""
    if params.state or params.district or params.municipality:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality
        )
    return await db_manager.get_drainage(
        year=params.year,
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )


@router.get("/api/weather", response_model=WeatherResponse)
async def get_weather(params: TemporalLocationHierarchyFilter = Depends()):
    """Retrieve unified weather parameters, annual rainfall metrics, and historical trends (2017-2025)."""
    if params.state or params.district or params.municipality:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality
        )
    return await db_manager.get_weather(
        year=params.year,
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )


@router.get("/api/geoai/landcover", response_model=List[LandCoverItem])
async def get_geoai_landcover(params: TemporalLocationHierarchyFilter = Depends()):
    """Retrieve built-up, vegetation, water bodies, and building footprints for urban growth tracking."""
    if params.state or params.district or params.municipality or params.ward_id:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality,
            ward_id=params.ward_id
        )

    records = await db_manager.get_ward_features(
        ward_id=params.ward_id,
        year=params.year,
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )
    landcover_trends: List[LandCoverItem] = []

    for r in records:
        b_pct = float(r.get("builtup_percentage") if r.get("builtup_percentage") is not None else (r.get("builtup_pct") or 0.0))
        b_area = float(r.get("builtup_area_km2") or 0.0)
        w_area = float(r.get("ward_area_km2") or 5.0)
        v_pct = round(max(0.0, 100.0 - b_pct), 2)
        v_area = round(max(0.0, w_area - b_area), 4)

        landcover_trends.append(
            LandCoverItem(
                ward_id=str(r.get("ward_id") or ""),
                ward_no=int(r.get("ward_no") or 0),
                ward_name=str(r.get("ward_name") or ""),
                year=int(r.get("year") or 0),
                builtup_area_km2=round(b_area, 4),
                builtup_pct=round(b_pct, 2),
                veg_area_km2=v_area,
                vegetation_pct=v_pct,
                water_area_km2=round(float(r.get("water_area_km2") or 0.0), 4),
                water_pct=round(float(r.get("water_percentage") if r.get("water_percentage") is not None else (r.get("water_pct") or 0.0)), 2),
                cropland_pct=round(float(r.get("cropland_area_km2") if r.get("cropland_area_km2") is not None else (r.get("cropland_pct") or 0.0)), 2),
                bareland_pct=round(float(r.get("bareland_area_km2") if r.get("bareland_area_km2") is not None else (r.get("bareland_pct") or 0.0)), 2),
                urban_expansion_rate=round(float(r.get("builtup_growth_1y") or r.get("urban_expansion_rate") or 0.0), 4),
                population_total=int(round(float(r.get("population_total") or 0))),
                households_total=int(round(float(r.get("households_total") or 0))),
                water_demand_mld=round(float(r.get("water_demand_mld") or 0.0), 4),
                water_supply_mld=round(float(r.get("water_supply_mld") or 0.0), 4),
                sewer_demand_mld=round(float(r.get("sewer_demand_mld") or 0.0), 4),
                building_count=int(round(float(r.get("building_count") or 0))),
                building_residential_count=int(round(float(r.get("building_residential_count") or 0))),
                building_commercial_count=int(round(float(r.get("building_commercial_count") or 0))),
                building_industrial_count=int(round(float(r.get("building_industrial_count") or 0))),
            )
        )
    return landcover_trends


@router.get("/api/geoai/urban-growth")
async def get_geoai_urban_growth(
    period: str = Query("2017_to_2025"),
    params: LocationHierarchyFilter = Depends()
):
    """Retrieve pairwise land transition matrices and builtup growth (hectares) per ward."""
    try:
        if params.state or params.district or params.municipality:
            await db_manager.validate_location_hierarchy(
                state=params.state,
                district=params.district,
                municipality=params.municipality
            )

        changes = await db_manager.get_temporal_changes(
            period=period,
            state=params.state,
            district=params.district,
            municipality=params.municipality
        )
        try:
            parts = period.split("_to_")
            start_yr, end_yr = int(parts[0]), int(parts[1])
            elapsed_years = max(1.0, float(end_yr - start_yr))
        except Exception:
            elapsed_years = 8.0

        enriched_changes = []
        for c in changes:
            growth_ha = float(c["builtup_growth_km2"] * 100.0)
            loss_ha = float(c["vegetation_loss_km2"] * 100.0)

            enriched_changes.append({
                "ward_id": str(c["ward_id"]),
                "ward_no": int(c["ward_no"]),
                "ward_name": str(c["ward_name"]),
                "builtup_start_pct": float(c["start_builtup_pct"]),
                "builtup_end_pct": float(c["end_builtup_pct"]),
                "builtup_growth_hectares": round(growth_ha, 3),
                "vegetation_loss_hectares": round(loss_ha, 3),
                "water_body_change_pct": round(float(c["end_water_pct"] - c["start_water_pct"]), 3),
                "expansion_rate_pct_yr": round(float((c["end_builtup_pct"] - c["start_builtup_pct"]) / elapsed_years), 4)
            })
        return enriched_changes
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch urban growth data: {str(e)}")


@router.get("/api/gis/boundaries")
async def get_gis_boundaries(params: LocationHierarchyFilter = Depends()):
    """Retrieves spatial boundary geometries (WKT and GeoJSON polygons) for wards."""
    if params.state or params.district or params.municipality:
        await db_manager.validate_location_hierarchy(
            state=params.state,
            district=params.district,
            municipality=params.municipality
        )

    gj = await gis_engine.get_ward_geojson(
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )
    if gj:
        return gj
    return await gis_engine.get_ward_boundaries(
        state=params.state,
        district=params.district,
        municipality=params.municipality
    )
