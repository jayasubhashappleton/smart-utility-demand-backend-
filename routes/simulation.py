# This module handles 2 endpoints for the 7-stock discrete System Dynamics feedback simulation and causal loop diagrams (CLD):
import logging
from fastapi import APIRouter, HTTPException
from typing import List
from routes.deps import sd_engine, forecasting_engine, db_manager
from services.system_dynamics import get_cld_structure
from schemas.api_models import (
    ScenarioSimulationRequest,
    SystemDynamicsOutput,
)

logger = logging.getLogger("GeoUtilitySimulation")
router = APIRouter(tags=["Simulation & System Dynamics"])


@router.get("/api/system-dynamics/cld")
async def get_system_dynamics_cld():
    """Retrieves Causal Loop Diagram (CLD) nodes, links, and feedback loop definitions for the 7-stock simulation."""
    try:
        return get_cld_structure()
    except Exception as e:
        logger.error(f"Failed to retrieve CLD structure: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve CLD structure: {str(e)}"
        )


@router.post("/api/simulate", response_model=List[SystemDynamicsOutput])
async def simulate_scenario(req: ScenarioSimulationRequest):
    """Executes real-time 7-stock discrete System Dynamics feedback simulation without modifying the primary database."""
    try:
        params = {
            "pop_growth_multiplier": req.pop_growth_multiplier,
            "lpcd": req.lpcd,
            "nrw": req.nrw,
            "water_reuse": req.water_reuse
        }
        years = await db_manager.get_simulation_years()

        target_ward = str(req.ward_id).strip() if req.ward_id and str(req.ward_id).strip().lower() not in ("all", "corporation", "none", "", "null") else None
        if target_ward:
            ml_base = await forecasting_engine.get_ml_baseline_for_ward(target_ward)
            if not ml_base:
                raise HTTPException(status_code=404, detail=f"Ward '{target_ward}' not found.")
            return await sd_engine.simulate_ward_sd(target_ward, years, params, exogenous_ml_baseline=ml_base)

        ml_baselines_all = await forecasting_engine.get_ml_baselines_by_ward()
        return await sd_engine.run_sd_simulation_for_all_wards(params, exogenous_ml_baselines_by_ward=ml_baselines_all)
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except (KeyError, LookupError) as le:
        raise HTTPException(status_code=404, detail=str(le))
    except Exception as e:
        logger.error(f"System dynamics simulation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"System Dynamics simulation error: {str(e)}"
        )

