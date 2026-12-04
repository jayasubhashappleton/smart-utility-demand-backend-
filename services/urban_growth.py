import logging
import numpy as np
from typing import Dict, Any, Optional

from core.config import settings
from database.db_manager import DatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("UrbanGrowthEngine")


class UrbanGrowthEngine:
    def __init__(self, db_path: Optional[str] = None, weights: Optional[Dict[str, float]] = None, db_manager: Optional[DatabaseManager] = None):
        self.db_path = db_path or settings.DB_PATH
        self.db_manager = db_manager or DatabaseManager(self.db_path)
        self.weights = weights or {
            "population_growth": 0.35,
            "builtup_growth": 0.35,
            "building_growth": 0.15,
            "road_growth": 0.15
        }

    def calculate_udii(self, pop_growth: float, builtup_growth: float, building_growth: float, road_growth: float) -> float:
        """Calculates normalized Urban Development Intensity Index (UDII)."""
        n_pop = np.clip(pop_growth, 0.0, 1.0)
        n_built = np.clip(builtup_growth, 0.0, 1.0)
        n_build = np.clip(building_growth, 0.0, 1.0)
        n_road = np.clip(road_growth, 0.0, 1.0)

        udii = (
            self.weights["population_growth"] * n_pop +
            self.weights["builtup_growth"] * n_built +
            self.weights["building_growth"] * n_build +
            self.weights["road_growth"] * n_road
        )
        return float(np.clip(udii, 0.0, 1.0))

    def detect_shocks_statistical(self, historical_growth_series: list, current_growth: float, threshold: float = 2.0) -> int:
        """Detects growth shocks using 2-sigma standard deviation thresholding."""
        if len(historical_growth_series) < 3:
            return 0
        mean_g = np.mean(historical_growth_series)
        std_g = np.std(historical_growth_series)
        if std_g == 0:
            return 0
        if current_growth > mean_g + (threshold * std_g):
            return 1
        return 0

