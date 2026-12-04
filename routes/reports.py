# This module handles 2 endpoints for compiling diagnostic reports and executing read-only SQL queries:
import asyncio
import logging
from fastapi import APIRouter, Query, HTTPException
from typing import Optional
from routes.deps import db_manager

logger = logging.getLogger("GeoUtilityReports")
router = APIRouter(tags=["Reports & Query Engine"])

# Limit concurrent report generations to 2 per worker to protect Supabase pool limits
report_semaphore = asyncio.Semaphore(2)


@router.get("/api/reports")
async def get_reports(ward_id: Optional[str] = Query(None), year: Optional[int] = Query(None, ge=2000, le=2099)):
    """Compile a formal executive PDF/CSV report structure for direct download preview."""
    try:
        async with report_semaphore:
            effective_year = year or await db_manager.get_latest_available_year()
            if ward_id:
                alerts, ward_data, history = await asyncio.gather(
                    db_manager.get_alerts(effective_year),
                    db_manager.get_ward_by_id(ward_id, effective_year),
                    db_manager.get_ward_history(ward_id),
                )
                if not ward_data:
                    raise HTTPException(status_code=404, detail=f"Ward '{ward_id}' not found.")
                ward_alerts = [a for a in alerts if a["ward_id"] == ward_id]

                return {
                    "title": f"MTMC SMART CIVIC UTILITIES WARD REPORT - {effective_year}",
                    "ward_id": ward_id,
                    "area_km2": ward_data["ward_area_km2"],
                    "population_total": ward_data.get("population_total", 0),
                    "households_total": ward_data.get("households_total", 0),
                    "metrics": {
                        "builtup_percentage": ward_data.get("builtup_percentage", 0.0),
                        "vegetation_percentage": ward_data.get("vegetation_percentage", round(max(0.0, 100.0 - float(ward_data.get("builtup_percentage") or 0.0)), 2)),
                        "water_supply_mld": ward_data.get("water_supply_mld", 0.0),
                        "water_demand_mld": ward_data.get("water_demand_mld", 0.0),
                        "sewer_coverage_percentage": ward_data.get("sewer_coverage_percentage", min(100.0, round((float(ward_data.get("sewer_connections") or 0.0) / max(1.0, float(ward_data.get("households_total") or 1.0))) * 100.0, 2))),
                        "drainage_length_km": ward_data.get("drainage_length_km", 0.0)
                    },
                    "alerts": ward_alerts,
                    "history": [{"year": h["year"], "population": h.get("population_total", 0), "builtup_pct": h.get("builtup_percentage", 0.0)} for h in history]
                }
            else:
                # Global executive summary report - each coroutine uses its own pooled connection
                alerts, water_data, water_demand, sewer_data, drainage_data = await asyncio.gather(
                    db_manager.get_alerts(effective_year),
                    db_manager.get_water_supply(year),
                    db_manager.get_water_demand(year),
                    db_manager.get_sewerage(year),
                    db_manager.get_drainage(year),
                )

                return {
                    "title": f"MTMC CIVIC UTILITY MANAGEMENT EXECUTIVE REPORT - {effective_year}",
                    "summary": {
                        "total_wards": 64,
                        "overall_water_supply_mld": water_data["total_supply_mld"],
                        "overall_water_demand_mld": water_demand["total_demand_mld"],
                        "net_water_deficit_mld": water_demand["net_deficit_mld"],
                        "stp_utilization_percentage": sewer_data["stp_utilization_percentage"],
                        "critical_water_deficit_wards": water_demand.get("critical_wards_count", 0),
                        "flood_prone_hotspots": drainage_data.get("flood_prone_hotspots_count", drainage_data.get("high_vulnerability_wards_count", 0))
                    },
                    "active_alerts_count": len(alerts)
                }
    except HTTPException:
        raise
    except (KeyError, LookupError) as le:
        raise HTTPException(status_code=404, detail=str(le))
    except Exception as e:
        logger.error(f"Report generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to compile report: {str(e)}"
        )
