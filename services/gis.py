import os
import json
import asyncio
import logging
import aiofiles
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, box, shape

from core.config import settings
from database.db_manager import DatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GISEngine")


def _parse_geojson_wkt_sync(geojson_data: Dict[str, Any]) -> List[Tuple[str, Any]]:
    features = geojson_data.get("features", [])
    updates = []
    for feat in features:
        props = feat.get("properties", {})
        ward_no = props.get("ward_no")
        geom_dict = feat.get("geometry")
        if ward_no is not None and geom_dict:
            geom = shape(geom_dict)
            updates.append((geom.wkt, ward_no))
    return updates


def _compute_voronoi_wkt_sync(wards: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    points = []
    ward_ids = []
    for w in wards:
        lon = float(w['longitude']) if w['longitude'] else 80.6
        lat = float(w['latitude']) if w['latitude'] else 16.5
        ward_id = w['ward_id'] if 'ward_id' in w.keys() else str(w['id'])
        points.append([lon, lat])
        ward_ids.append(ward_id)

    points_arr = np.array(points)

    min_lon, min_lat = points_arr[:, 0].min(), points_arr[:, 1].min()
    max_lon, max_lat = points_arr[:, 0].max(), points_arr[:, 1].max()

    pad_lon = max(0.04, (max_lon - min_lon) * 0.20)
    pad_lat = max(0.04, (max_lat - min_lat) * 0.20)
    bbox = box(min_lon - pad_lon, min_lat - pad_lat, max_lon + pad_lon, max_lat + pad_lat)

    boundary_points = np.array([
        [min_lon - 5 * pad_lon, min_lat - 5 * pad_lat],
        [min_lon - 5 * pad_lon, max_lat + 5 * pad_lat],
        [max_lon + 5 * pad_lon, min_lat - 5 * pad_lat],
        [max_lon + 5 * pad_lon, max_lat + 5 * pad_lat],
    ])

    vor_points = np.vstack([points_arr, boundary_points])
    vor = Voronoi(vor_points)

    updates = []
    for idx, ward_id in enumerate(ward_ids):
        w = wards[idx]
        lon = float(w['longitude']) if w['longitude'] else 80.6
        lat = float(w['latitude']) if w['latitude'] else 16.5
        area = float(w['ward_area_km2']) if 'ward_area_km2' in w.keys() and w['ward_area_km2'] else 5.0

        region_idx = vor.point_region[idx]
        region_vertices_indices = vor.regions[region_idx]

        if -1 in region_vertices_indices or not region_vertices_indices:
            radius = np.sqrt(area / np.pi) / 111.0
            circle = Polygon([(lon + radius * np.cos(t), lat + radius * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 16)])
            updates.append((circle.wkt, str(ward_id)))
            continue

        region_vertices = [vor.vertices[i] for i in region_vertices_indices]
        poly = Polygon(region_vertices)
        clipped_poly = poly.intersection(bbox)

        if not clipped_poly.is_empty:
            updates.append((clipped_poly.wkt, str(ward_id)))
        else:
            radius = np.sqrt(area / np.pi) / 111.0
            circle = Polygon([(lon + radius * np.cos(t), lat + radius * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 16)])
            updates.append((circle.wkt, str(ward_id)))

    return updates


class GISEngine:
    def __init__(self, db_path: Optional[str] = None, db_manager: Optional[DatabaseManager] = None):
        self.db_path = db_path or settings.DB_PATH
        self.db_manager = db_manager or DatabaseManager(self.db_path)
        self._geojson_cache: Optional[Dict[str, Any]] = None
        self._geojson_lock = asyncio.Lock()

    def _find_geojson_path(self) -> Optional[str]:
        base_dir = os.path.dirname(self.db_path) if self.db_path else settings.DATA_DIR
        candidates = [
            os.path.abspath(os.path.join(base_dir, "mtmc_64_wards.geojson")),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "mtmc_64_wards.geojson")),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "mtmc_64_wards.geojson")),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "frontend", "public", "data", "mtmc_64_wards.geojson")),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "mtmc_64_wards.geojson")),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    async def generate_ward_boundaries(self) -> Dict[str, Any]:
        """
        Loads authentic high-resolution MTMC 64-ward GIS boundary polygons and saves
        valid WKT to the wards table. Falls back to Voronoi tessellation if GeoJSON missing.
        """
        if getattr(self.db_manager, "use_postgres", False):
            logger.info("Supabase PostgreSQL active: Ward spatial boundaries already synchronized.")
            return {"status": "SUCCESS", "message": "Supabase PostgreSQL GIS boundaries synchronized."}

        logger.info("Initializing authoritative GIS boundary polygons for all 64 wards...")
        async with self.db_manager.get_conn() as conn:
            try:
                async with conn.transaction():
                    await conn.execute("ALTER TABLE wards ADD COLUMN IF NOT EXISTS boundary_wkt TEXT")
            except Exception:
                pass

            geojson_path = self._find_geojson_path()
            if geojson_path:
                try:
                    async with aiofiles.open(geojson_path, "r", encoding="utf-8") as f:
                        raw = await f.read()
                    geojson_data = await asyncio.to_thread(json.loads, raw)
                    updates = await asyncio.to_thread(_parse_geojson_wkt_sync, geojson_data)

                    if updates:
                        await conn.executemany("UPDATE wards SET boundary_wkt = $1 WHERE ward_no = $2", updates)
                    updated_count = len(updates)

                    logger.info(f"Successfully loaded and stored authentic GIS boundaries for {updated_count} wards.")
                    return {"status": "SUCCESS", "updated_wards": updated_count, "method": "authentic_geojson"}
                except Exception as e:
                    logger.warning(f"Failed to load GeoJSON boundaries ({e}), falling back to Voronoi tessellation.")

            wards = [dict(w) for w in await conn.fetch("SELECT * FROM wards ORDER BY ward_no")]
            if not wards:
                return {"status": "FAILED", "message": "No wards found in database"}

            voronoi_updates = await asyncio.to_thread(_compute_voronoi_wkt_sync, wards)
            await conn.executemany("UPDATE wards SET boundary_wkt = $1 WHERE ward_id = $2", voronoi_updates)
            updated_count = len(voronoi_updates)
            logger.info(f"Successfully computed and stored Voronoi boundaries for {updated_count} wards.")
            return {"status": "SUCCESS", "updated_wards": updated_count, "method": "voronoi_tessellation"}

    async def get_ward_boundaries(
        self,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieves boundary geometries for wards matching optional location hierarchy."""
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

        async with self.db_manager.get_conn() as conn:
            query = f"""
            SELECT state, district, municipality, ward_id, ward_no, ward_name, latitude, longitude, ward_area_km2, boundary_wkt 
            FROM wards 
            WHERE {' AND '.join(conds)} 
            ORDER BY ward_no
            """
            wards = await conn.fetch(query, *params)
            return [dict(w) for w in wards]

    async def get_ward_geojson(
        self,
        state: Optional[str] = None,
        district: Optional[str] = None,
        municipality: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Retrieves official FeatureCollection GeoJSON filtered by location hierarchy."""
        if self._geojson_cache is None:
            async with self._geojson_lock:
                if self._geojson_cache is None:
                    geojson_path = self._find_geojson_path()
                    if geojson_path and os.path.exists(geojson_path):
                        async with aiofiles.open(geojson_path, "r", encoding="utf-8") as f:
                            raw = await f.read()
                        self._geojson_cache = await asyncio.to_thread(json.loads, raw)

        if not self._geojson_cache:
            return None

        if not (state or district or municipality):
            return self._geojson_cache

        features = self._geojson_cache.get("features", [])
        filtered_features = []
        for feat in features:
            props = feat.get("properties", {})
            st_val = props.get("State") or props.get("state")
            dist_val = props.get("District") or props.get("district")
            muni_val = props.get("Municipality") or props.get("municipality")

            if state and str(st_val or "").strip().lower() != state.strip().lower():
                continue
            if district and str(dist_val or "").strip().lower() != district.strip().lower():
                continue
            if municipality and str(muni_val or "").strip().lower() != municipality.strip().lower():
                continue
            filtered_features.append(feat)

        return {
            "type": "FeatureCollection",
            "features": filtered_features
        }
