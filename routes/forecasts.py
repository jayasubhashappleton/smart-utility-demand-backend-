# This module handles the unified predictive demand forecasting API (water and sewer), multi-scenario simulations, and ML model validation metrics:
import asyncio
import logging
from typing import Optional, List, Union, Dict, Any
from fastapi import APIRouter, HTTPException, Query
from core.config import settings
from routes.deps import db_manager, forecasting_engine
from schemas.api_models import (
    UnifiedForecastRequest,
    UnifiedForecastResponse,
    WardForecastGroup,
    YearlyForecastItem,
    ModelBreakdown,
    ModelMetricOut,
    ForecastOutputModel,
    PipelineLengthForecastRequest,
    PipelineLengthForecastResponse,
    YearlyPipelineItem,
    WardPipelineGroup,
    SimpleYearlyPipelineItem,
)

logger = logging.getLogger("GeoUtilityForecasts")
router = APIRouter(tags=["Forecasts & Machine Learning"])


def _build_yearly_forecast_item(r: dict, utility_sector: str) -> YearlyForecastItem:
    """Helper to construct YearlyForecastItem tailored strictly to requested utility_sector."""
    pop = int(round(float(r.get("population_total", 0))))
    hh = int(round(float(r.get("households_total", 0))))
    year = int(r["year"])

    wat_demand = None
    wat_low = None
    wat_upp = None
    wat_breakdown = None

    sew_demand = None
    sew_low = None
    sew_upp = None
    sew_breakdown = None

    proj_features = {
        "builtup_area_km2": round(float(r.get("builtup_area_km2", 0.0)), 3),
        "builtup_pct": round(float(r.get("builtup_percentage", 0.0)), 1),
    }

    if utility_sector == "water demand":
        wat_rf = float(r.get("rf_mld", 0.0))
        wat_xgb = float(r.get("xgb_mld", 0.0))
        wat_arima = float(r.get("arima_mld", 0.0))
        wat_ens = float(r.get("water_demand_mld", 0.0))

        wat_demand = round(wat_ens, 3)
        wat_low = round(float(r.get("lower_bound", wat_ens * 0.95)), 3)
        wat_upp = round(float(r.get("upper_bound", wat_ens * 1.05)), 3)
        wat_breakdown = ModelBreakdown(
            random_forest_mld=round(wat_rf, 3),
            xgboost_mld=round(wat_xgb, 3),
            arima_mld=round(wat_arima, 3),
            ensemble_mld=round(wat_ens, 3),
        )
        proj_features["water_connections"] = int(round(float(r.get("water_connections", 0.0))))
        proj_features["water_pipeline_length_km"] = round(float(r.get("water_pipeline_length_km", 0.0)), 2)
        proj_features["per_capita_lpcd"] = round(float(r.get("per_capita_water_demand_lpcd", 135.0)), 1)
    else:  # "water sewage"
        sew_rf = float(r.get("rf_sewer", 0.0))
        sew_xgb = float(r.get("xgb_sewer", 0.0))
        sew_arima = float(r.get("arima_sewer", 0.0))
        sew_ens = float(r.get("sewer_demand_mld", 0.0))

        sew_demand = round(sew_ens, 3)
        sew_low = round(float(r.get("sewer_lower_bound", sew_ens * 0.95)), 3)
        sew_upp = round(float(r.get("sewer_upper_bound", sew_ens * 1.05)), 3)
        sew_breakdown = ModelBreakdown(
            random_forest_mld=round(sew_rf, 3),
            xgboost_mld=round(sew_xgb, 3),
            arima_mld=round(sew_arima, 3),
            ensemble_mld=round(sew_ens, 3),
        )
        proj_features["sewer_connections"] = int(round(float(r.get("sewer_connections", 0.0))))
        proj_features["sewer_pipeline_length_km"] = round(float(r.get("sewer_pipeline_length_km", 0.0)), 2)

    return YearlyForecastItem(
        year=year,
        population_total=pop,
        households_total=hh,
        water_demand_mld=wat_demand,
        water_lower_bound_mld=wat_low,
        water_upper_bound_mld=wat_upp,
        water_model_breakdown=wat_breakdown,
        sewer_demand_mld=sew_demand,
        sewer_lower_bound_mld=sew_low,
        sewer_upper_bound_mld=sew_upp,
        sewer_model_breakdown=sew_breakdown,
        projected_features=proj_features,
    )


@router.post("/api/forecast", response_model=UnifiedForecastResponse, response_model_exclude_none=True)
async def post_forecast(payload: UnifiedForecastRequest):
    """
    Unified multi-target ML demand forecast endpoint.
    Predicts Population along with either Water Demand or Water Sewage based on requested utility_sector.
    Supports single ward (with database existence check) or 'AllWards' (all 64 wards).
    """
    try:
        is_all = payload.ward_id.strip().lower() in ("allwards", "all_wards", "all", "corporation")
        
        # Validate hierarchy progressively against database
        await db_manager.validate_location_hierarchy(
            state=payload.state,
            district=payload.district,
            municipality=payload.municipality,
            ward_id=None if is_all else payload.ward_id
        )

        all_wards = await db_manager.get_all_wards(
            state=payload.state,
            district=payload.district,
            municipality=payload.municipality
        )
        matched_ward = None

        if not is_all:
            target_str = payload.ward_id.strip().lower()
            matched_ward = next(
                (
                    w for w in all_wards
                    if str(w["ward_id"]).lower() == target_str
                    or str(w["ward_no"]) == target_str
                    or target_str in str(w["ward_name"]).lower()
                ),
                None
            )
            if not matched_ward:
                raise HTTPException(
                    status_code=404,
                    detail=f"Ward '{payload.ward_id}' not found in municipality '{payload.municipality}'."
                )
            resolved_ward_id = matched_ward["ward_id"]
        else:
            resolved_ward_id = "all"

        # Determine latest database historical year and earliest valid forecast year
        latest_hist_year = await db_manager.get_latest_available_year()
        first_forecast_year = latest_hist_year + 1

        if payload.year_start is not None and payload.year_end is not None and payload.year_start > payload.year_end:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid year range: year_start ({payload.year_start}) cannot be greater than year_end ({payload.year_end})."
            )

        # Case 1: Entire requested range is in historical database years -> No forecast available
        if payload.year_end is not None and payload.year_end <= latest_hist_year:
            raise HTTPException(
                status_code=400,
                detail=f"No forecast available. The requested years ({payload.year_start or 'earliest'}–{payload.year_end}) are historical records already present in the database. Forecasts are only available for future years ({first_forecast_year} onwards)."
            )

        # Case 2: Range starts in historical years -> Skip historical years and clamp start to first_forecast_year
        effective_start = payload.year_start if payload.year_start is not None else first_forecast_year
        if effective_start <= latest_hist_year:
            effective_start = first_forecast_year

        sim_years = await db_manager.get_simulation_years()
        effective_end = payload.year_end if payload.year_end is not None else sim_years[-1]

        # Call the live ML forecasting engine in RAM
        live_rows = await forecasting_engine.predict_live(
            ward_id=resolved_ward_id,
            year_start=effective_start,
            year_end=effective_end
        )

        if not live_rows:
            raise HTTPException(
                status_code=404,
                detail=f"No forecast predictions available for '{payload.ward_id}' in range {effective_start}–{effective_end}."
            )

        # Branch A: All Wards requested
        if is_all:
            wards_map: dict = {}
            for r in live_rows:
                w_no = int(r.get("ward_no", 0))
                if w_no not in wards_map:
                    wards_map[w_no] = {
                        "ward_id": str(r.get("ward_id", f"Ward {w_no}")),
                        "ward_no": w_no,
                        "ward_name": str(r.get("ward_name", f"Ward {w_no}")),
                        "rows": []
                    }
                wards_map[w_no]["rows"].append(r)

            ward_groups: List[WardForecastGroup] = []
            for w_no in sorted(wards_map.keys()):
                w_data = wards_map[w_no]
                w_rows = sorted(w_data["rows"], key=lambda x: int(x.get("year", 0)))
                f_items = [_build_yearly_forecast_item(r, payload.utility_sector) for r in w_rows]
                ward_groups.append(
                    WardForecastGroup(
                        ward_id=w_data["ward_id"],
                        ward_no=w_data["ward_no"],
                        ward_name=w_data["ward_name"],
                        forecasts=f_items
                    )
                )

            return UnifiedForecastResponse(
                ward_id="AllWards",
                utility_sector=payload.utility_sector,
                year_start=effective_start,
                year_end=effective_end,
                total_years_projected=effective_end - effective_start + 1,
                total_wards=len(ward_groups),
                wards=ward_groups
            )

        # Branch B: Single Ward requested
        live_rows.sort(key=lambda r: int(r.get("year", 0)))
        forecast_items = [_build_yearly_forecast_item(r, payload.utility_sector) for r in live_rows]

        return UnifiedForecastResponse(
            ward_id=resolved_ward_id,
            utility_sector=payload.utility_sector,
            ward_no=matched_ward.get("ward_no") if matched_ward else None,
            ward_name=matched_ward.get("ward_name") if matched_ward else None,
            year_start=effective_start,
            year_end=effective_end,
            total_years_projected=len(forecast_items),
            forecasts=forecast_items
        )
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except (KeyError, LookupError) as le:
        raise HTTPException(status_code=404, detail=str(le))
    except Exception as e:
        logger.error(f"Live forecast calculation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Forecast calculation failed: {str(e)}"
        )




@router.post(
    "/api/pipelength_forcast",
    response_model=Union[List[SimpleYearlyPipelineItem], Dict[str, List[SimpleYearlyPipelineItem]]],
    response_model_exclude_none=True
)
async def pipelength_forcast(payload: PipelineLengthForecastRequest):
    """
    Predicts Water Pipeline Length and Sewer Pipeline Length using the Extra Trees Regressor Pipeline.
    Supports single ward (with database progressive hierarchy check) or 'AllWards' (all 64 wards).
    Returns clean yearly list of [ {year, water_pipeline_length_km, sewer_pipeline_length_km}, ... ].
    Features (building counts, population, builtup) grow dynamically using ward historical CAGR without hardcoded defaults.
    """
    try:
        is_all = payload.ward_id.strip().lower() in ("allwards", "all_wards", "all", "corporation")

        # Validate hierarchy progressively against database
        await db_manager.validate_location_hierarchy(
            state=payload.state,
            district=payload.district,
            municipality=payload.municipality,
            ward_id=None if is_all else payload.ward_id
        )

        all_wards = await db_manager.get_all_wards(
            state=payload.state,
            district=payload.district,
            municipality=payload.municipality
        )
        matched_ward = None

        if not is_all:
            target_str = payload.ward_id.strip().lower()
            matched_ward = next(
                (
                    w for w in all_wards
                    if str(w["ward_id"]).lower() == target_str
                    or str(w["ward_no"]) == target_str
                    or target_str in str(w["ward_name"]).lower()
                ),
                None
            )
            if not matched_ward:
                raise HTTPException(
                    status_code=404,
                    detail=f"Ward '{payload.ward_id}' not found in municipality '{payload.municipality}'."
                )
            resolved_ward_id = matched_ward["ward_id"]
        else:
            resolved_ward_id = "all"

        # Determine latest database historical year and earliest valid forecast year
        latest_hist_year = await db_manager.get_latest_available_year()
        first_forecast_year = latest_hist_year + 1

        if payload.year_start is not None and payload.year_end is not None and payload.year_start > payload.year_end:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid year range: year_start ({payload.year_start}) cannot be greater than year_end ({payload.year_end})."
            )

        # Case 1: Entire requested range is in historical database years -> No forecast available
        if payload.year_end is not None and payload.year_end <= latest_hist_year:
            raise HTTPException(
                status_code=400,
                detail=f"No forecast available. The requested years ({payload.year_start or 'earliest'}–{payload.year_end}) are historical records already present in the database. Forecasts are only available for future years ({first_forecast_year} onwards)."
            )

        # Case 2: Range starts in historical years -> Skip historical years and clamp start to first_forecast_year
        effective_start = payload.year_start if payload.year_start is not None else first_forecast_year
        if effective_start <= latest_hist_year:
            effective_start = first_forecast_year

        sim_years = await db_manager.get_simulation_years()
        effective_end = payload.year_end if payload.year_end is not None else sim_years[-1]

        # Call live Extra Trees forecasting engine (dynamic CAGR automatically derived from historical data)
        live_rows = await forecasting_engine.predict_pipeline_length_live(
            state=payload.state,
            district=payload.district,
            municipality=payload.municipality,
            ward_id=resolved_ward_id,
            year_start=effective_start,
            year_end=effective_end
        )

        if not live_rows:
            raise HTTPException(
                status_code=404,
                detail=f"No pipeline length forecast predictions available for '{payload.ward_id}' in range {effective_start}–{effective_end}."
            )

        # Branch A: All Wards requested
        if is_all:
            wards_map: dict = {}
            for r in live_rows:
                w_no = int(r.get("ward_no", 0))
                if w_no not in wards_map:
                    wards_map[w_no] = {
                        "ward_id": str(r.get("ward_id", f"Ward {w_no}")),
                        "ward_no": w_no,
                        "ward_name": str(r.get("ward_name", f"Ward {w_no}")),
                        "rows": []
                    }
                wards_map[w_no]["rows"].append(r)

            return {
                w_data["ward_id"]: [
                    SimpleYearlyPipelineItem(
                        year=int(r["year"]),
                        water_pipeline_length_km=round(float(r["water_pipeline_length_km"]), 2),
                        sewer_pipeline_length_km=round(float(r["sewer_pipeline_length_km"]), 2),
                    )
                    for r in sorted(w_data["rows"], key=lambda x: int(x.get("year", 0)))
                ]
                for w_no, w_data in sorted(wards_map.items())
            }

        # Branch B: Single Ward requested
        live_rows.sort(key=lambda r: int(r.get("year", 0)))
        return [
            SimpleYearlyPipelineItem(
                year=int(r["year"]),
                water_pipeline_length_km=round(float(r["water_pipeline_length_km"]), 2),
                sewer_pipeline_length_km=round(float(r["sewer_pipeline_length_km"]), 2),
            )
            for r in live_rows
        ]
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except (KeyError, LookupError) as le:
        raise HTTPException(status_code=404, detail=str(le))
    except Exception as e:
        logger.error(f"Live pipeline length forecast calculation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline length forecast calculation failed: {str(e)}"
        )


@router.get("/api/forecasts/scenarios", response_model=List[ForecastOutputModel])
async def get_scenario_forecasts(
    ward_id: Optional[str] = Query(None),
    year: Optional[int] = Query(None, ge=2020, le=2099),
    scenario: Optional[str] = Query(None)
):
    """Retrieve live ML scenario demand projections computed in RAM."""
    try:
        return await db_manager.get_forecast_outputs(ward_id=ward_id, year=year, scenario=scenario)
    except Exception as e:
        logger.error(f"Error fetching scenario forecasts: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to fetch scenario forecasts: {str(e)}")


_metrics_init_lock = asyncio.Lock()


@router.get("/api/metrics", response_model=List[ModelMetricOut])
async def get_model_metrics():
    """Retrieve machine learning expanding-window validation metrics (single-flight fallback)."""
    try:
        metrics = await db_manager.get_model_metrics()
        if not metrics:
            async with _metrics_init_lock:
                metrics = await db_manager.get_model_metrics()
                if not metrics:
                    val_report = await forecasting_engine.run_time_based_validation()
                    await forecasting_engine.save_validation_metrics_to_db(val_report)
                    metrics = await db_manager.get_model_metrics()
        return metrics
    except Exception as e:
        logger.error(f"Error retrieving model metrics: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve model validation metrics: {str(e)}")

