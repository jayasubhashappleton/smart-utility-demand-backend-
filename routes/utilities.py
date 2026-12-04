# This module handles city infrastructure services: water supply, water demand, sewage networks, single ward utility telemetry, system alerts, and infrastructure gap assessments.
import logging
from fastapi import APIRouter, Query, HTTPException
from typing import Optional
from routes.deps import db_manager

logger = logging.getLogger("GeoUtilityUtilities")
router = APIRouter(tags=["Utilities & Services"])


@router.get("/api/alerts")
async def get_alerts(year: Optional[int] = Query(None)):
    """Retrieve warning logs, critical deficits, and recommendation suggestions."""
    try:
        return await db_manager.get_alerts(year)
    except Exception as e:
        logger.error(f"Error retrieving alerts: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve alerts: {str(e)}")


@router.get("/api/infrastructure-gaps")
async def get_infrastructure_gaps(year: Optional[int] = Query(None), municipality: Optional[str] = Query(None)):
    """Retrieve automated infrastructure & service gaps with evidence, severity, and recommended actions."""
    try:
        return await db_manager.get_infrastructure_gaps(year=year, municipality=municipality)
    except Exception as e:
        logger.error(f"Error retrieving infrastructure gaps: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve infrastructure gaps: {str(e)}")
