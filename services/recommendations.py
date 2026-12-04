import asyncio
import logging
from typing import Dict, List, Any, Optional

from core.config import settings
from database.db_manager import DatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RecommendationEngine")


def _compute_recommendations_sync(
    wards: List[Dict[str, Any]],
    metrics_by_ward: Dict[int, Dict[str, Any]],
    forecasts_by_ward: Dict[str, List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """Synchronous CPU worker evaluating multi-criteria infrastructure priorities across all wards."""
    recommendations = []
    for w in wards:
        ward_id = str(w['ward_id']) if 'ward_id' in w.keys() else str(w['ward_no'])
        ward_no = w['ward_no']
        ward_name = w['ward_name'] if 'ward_name' in w.keys() else f"Ward {ward_no}"

        latest_metric = metrics_by_ward.get(ward_no)
        forecasts = forecasts_by_ward.get(ward_id, [])

        if not forecasts or not latest_metric:
            continue

        pumping_cap = (
            float(latest_metric.get('pumping_capacity'))
            if latest_metric.get('pumping_capacity')
            else (float(latest_metric.get('water_supply_mld') or 1.0) * 1.5)
        )
        pumping_cap = max(0.5, pumping_cap)

        # Rule 1: Infrastructure Expansion (Pumping / Supply Deficit)
        first_red = next((f for f in forecasts if f.get('network_status') == "Red"), None)
        first_yellow = next((f for f in forecasts if f.get('network_status') in ("Yellow", "Amber")), None)

        if first_red:
            deficit_val = float(first_red.get('simulated_supply_deficit') or 0.2)
            p50_val = float(first_red.get('p50') or 0.0)
            yr = int(first_red.get('year') or 2026)
            recommendations.append({
                "id": f"REC_PUMP_{ward_no}_{yr}",
                "ward_id": ward_id,
                "ward_no": ward_no,
                "ward_name": ward_name,
                "target_year": yr,
                "category": "Pumping Capacity",
                "problem": "Severe water pumping & transmission infrastructure deficit.",
                "evidence": f"Projected demand of {p50_val:.2f} MLD exceeds municipal pumping capacity of {pumping_cap:.2f} MLD by {deficit_val:.2f} MLD.",
                "severity": "CRITICAL",
                "recommended_action": f"Upgrade pumping station motors and expand raw water drawing feeder lines by at least {deficit_val * 1.25:.2f} MLD.",
                "expected_impact": "Completely resolves the water supply shortfall and stabilizes network distribution pressures.",
                "estimated_budget_lakhs": round(max(15.0, deficit_val * 80.0), 1),
                "urgency_window": "Immediate (0–3 Months)"
            })
        elif first_yellow:
            p50_val = float(first_yellow.get('p50') or 0.0)
            yr = int(first_yellow.get('year') or 2026)
            load_pct = (p50_val / pumping_cap) * 100.0
            recommendations.append({
                "id": f"REC_PUMP_WARN_{ward_no}_{yr}",
                "ward_id": ward_id,
                "ward_no": ward_no,
                "ward_name": ward_name,
                "target_year": yr,
                "category": "Pumping Capacity",
                "problem": "Pumping capacity approaching critical stress limit.",
                "evidence": f"Projected demand of {p50_val:.2f} MLD is operating at {load_pct:.1f}% of pumping capacity ({pumping_cap:.2f} MLD).",
                "severity": "HIGH",
                "recommended_action": "Introduce smart flow control valves to regulate peak hour surges and schedule a station electro-mechanical overhaul.",
                "expected_impact": "Prevents station overloading, reduces pump wear, and extends operational machinery lifespan.",
                "estimated_budget_lakhs": 12.5,
                "urgency_window": "Short-Term (3–6 Months)"
            })

        # Rule 2: Non-Revenue Water (NRW) Leakage Management
        w_supply = float(latest_metric.get('water_supply_mld') or 1.0)
        w_demand = float(latest_metric.get('water_demand_mld') or 1.0)
        loss_ratio = (w_demand - w_supply) / w_demand if w_demand > 0 else 0.0

        if loss_ratio < -0.15:  # supply significantly exceeds metered billed demand
            rec_yr = int(forecasts[0]['year'])
            recommendations.append({
                "id": f"REC_NRW_{ward_no}_{rec_yr}",
                "ward_id": ward_id,
                "ward_no": ward_no,
                "ward_name": ward_name,
                "target_year": rec_yr,
                "category": "NRW & Leakage",
                "problem": "High pipeline physical leakage & Non-Revenue Water (NRW) loss.",
                "evidence": f"Active distribution supply ({w_supply:.2f} MLD) exceeds metered ward requirement ({w_demand:.2f} MLD) by {abs(loss_ratio)*100:.1f}%, indicating significant trunkline leakage.",
                "severity": "HIGH",
                "recommended_action": "Deploy acoustic noise logger leak detectors and establish District Metered Area (DMA) continuous pressure boundaries.",
                "expected_impact": "Recovers unaccounted water, curtails raw extraction costs, and prevents local surface flooding.",
                "estimated_budget_lakhs": 18.0,
                "urgency_window": "Short-Term (3–6 Months)"
            })

        # Rule 3: Development Shock & Rapid Urbanization
        first_shock = next((f for f in forecasts if f.get('development_shock', 0) == 1), None)
        if first_shock:
            udii_val = float(first_shock.get('development_intensity', 0.0))
            rec_yr = int(first_shock['year'])
            recommendations.append({
                "id": f"REC_SHOCK_{ward_no}_{rec_yr}",
                "ward_id": ward_id,
                "ward_no": ward_no,
                "ward_name": ward_name,
                "target_year": rec_yr,
                "category": "Urban Growth Shock",
                "problem": "Rapid anomalous urban development shock flagged.",
                "evidence": f"Urban Development Intensity Index (UDII) reaches {udii_val:.2f}, crossing the 2-sigma anomaly threshold due to rapid built-up expansion.",
                "severity": "HIGH",
                "recommended_action": "Impose water-efficiency commercial building permits and mandate dual-plumbing rainwater harvesting in upcoming residential parcels.",
                "expected_impact": "Mitigates abrupt consumption surges on existing distribution pipelines and avoids sudden deficit crises.",
                "estimated_budget_lakhs": 8.0,
                "urgency_window": "Short-Term (3–6 Months)"
            })
    return recommendations


class RecommendationEngine:
    def __init__(self, db_path: Optional[str] = None, db_manager: Optional[DatabaseManager] = None):
        self.db_path = db_path or settings.DB_PATH
        self.db_manager = db_manager or DatabaseManager(self.db_path)

    async def generate_recommendations(self, scenario: str = "Business as Usual") -> List[Dict[str, Any]]:
        """
        Generates evidence-based municipal infrastructure recommendations
        based on forecast deficits, NRW loss metrics, and urban growth shocks.
        """
        logger.info(f"Generating actionable municipal recommendations for scenario: '{scenario}'...")
        try:
            # Compute scenario forecasts live in RAM via ML provider before/outside DB connection checkout
            live_forecasts = await self.db_manager.get_forecast_outputs(ward_id=None, scenario=scenario)

            latest_year = await self.db_manager.get_latest_available_year()
            async with self.db_manager.get_conn() as conn:
                wards = [dict(r) for r in await conn.fetch("SELECT * FROM wards ORDER BY ward_no")]

                # Pre-fetch all latest metrics for all wards in 1 single bulk query
                metrics_by_ward = {m['ward_no']: dict(m) for m in await conn.fetch("SELECT * FROM ward_yearly_data WHERE year = $1", latest_year)}

                # Fallback for any wards missing latest data
                missing_wards = [w['ward_no'] for w in wards if w['ward_no'] not in metrics_by_ward]
                if missing_wards:
                    for m in await conn.fetch("SELECT * FROM ward_yearly_data ORDER BY year DESC"):
                        wn = m['ward_no']
                        if wn in missing_wards and wn not in metrics_by_ward:
                            metrics_by_ward[wn] = dict(m)

            sim_years = await self.db_manager.get_simulation_years()
            rec_start = sim_years[0]
            rec_end = min(sim_years[0] + 4, sim_years[-1])

            forecasts_by_ward = {}
            for f in live_forecasts:
                if not (rec_start <= int(f['year']) <= rec_end):
                    continue
                wid = str(f['ward_id'])
                if wid not in forecasts_by_ward:
                    forecasts_by_ward[wid] = []
                forecasts_by_ward[wid].append(f)

            # Offload heavy scoring loop to worker thread
            recommendations = await asyncio.to_thread(
                _compute_recommendations_sync,
                wards,
                metrics_by_ward,
                forecasts_by_ward
            )

            logger.info(f"Generated {len(recommendations)} actionable recommendations for scenario: '{scenario}'.")
            return recommendations
        except Exception as e:
            logger.error(f"Error generating recommendations for scenario '{scenario}': {e}", exc_info=True)
            return []
