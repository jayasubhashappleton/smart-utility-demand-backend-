"""
Database Schema & Initialization Layer (Async asyncpg)
Manages PostgreSQL table DDL creation and data seeding:
- roles: seeded from DEFAULT_ROLES in .env
- developers: seeded from DEFAULT_DEVELOPERS in .env (DEV-1, DEV-2, ...)
- users: standard users table (no seeding — developer creates users)
- wards: seeded from data/mtmc_64_wards.geojson (64 wards with boundary WKT)
- ward_yearly_data: seeded from data/processed/processed_data.csv (2017-2025 historical telemetry)
- model_metrics: populated by ML validation pipeline
"""
import os
import json
import asyncio
import logging
from typing import Dict, Any, List
import bcrypt
import re
import pandas as pd
from shapely.geometry import shape

from core.auth import validate_password_strength

logger = logging.getLogger("GeoUtilityDB")


def _hash_password_sync(plain_pwd: str) -> str:
    return bcrypt.hashpw(plain_pwd.encode("utf-8"), bcrypt.gensalt(12)).decode("utf-8")


class DatabaseSchema:
    """
    Handles automatic table creation (DDL) and initial data seeding.
    """
    def __init__(self, connection_manager):
        self.conn_mgr = connection_manager

    async def init_supabase_database(self, force_seed: bool = False) -> Dict[str, Any]:
        """
        Auto-detects and provisions Supabase PostgreSQL tables and baseline data.
        1. Ensures roles, wards, users, developers, model_metrics, and ward_yearly_data tables exist.
        2. Drops obsolete tables (user_settings, forecast_data, forecast_outputs) if present.
        3. Seeds roles & developers from .env.
        4. Seeds 64 wards from data/mtmc_64_wards.geojson.
        5. Seeds 576 historical telemetry rows from data/processed/processed_data.csv.
        6. Leaves users table unseeded (created by developers via API).
        """
        async with self.conn_mgr.get_conn() as conn:
            try:
                # 0. Cleanly drop obsolete legacy tables if they still linger
                await conn.execute("""
                    DROP TABLE IF EXISTS user_settings CASCADE;
                    DROP TABLE IF EXISTS forecast_data CASCADE;
                    DROP TABLE IF EXISTS forecast_outputs CASCADE;
                """)

                # 1. Ensure all 6 core tables exist
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS roles (
                        role_id INTEGER PRIMARY KEY,
                        role TEXT NOT NULL UNIQUE,
                        permissions JSONB NOT NULL DEFAULT '{}'::jsonb
                    );
                """)

                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS wards (
                        state TEXT NOT NULL,
                        district TEXT NOT NULL,
                        municipality TEXT NOT NULL,
                        ward_id TEXT NOT NULL,
                        ward_no INTEGER NOT NULL,
                        ward_name TEXT NOT NULL,
                        latitude DOUBLE PRECISION NOT NULL,
                        longitude DOUBLE PRECISION NOT NULL,
                        ward_area_km2 DOUBLE PRECISION NOT NULL,
                        boundary_wkt TEXT NOT NULL,
                        PRIMARY KEY (state, district, municipality, ward_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_wards_hierarchy 
                    ON wards (state, district, municipality);
                """)

                await conn.execute("""
                    CREATE SEQUENCE IF NOT EXISTS user_id_seq START WITH 1 INCREMENT BY 1;
                """)
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY DEFAULT ('SUDF-' || nextval('user_id_seq')),
                        username TEXT NOT NULL,
                        role_id INTEGER NOT NULL REFERENCES roles(role_id) ON DELETE RESTRICT,
                        email TEXT NOT NULL CHECK (email ~* '^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$'),
                        hashed_password TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                await conn.execute("""
                    ALTER SEQUENCE user_id_seq OWNED BY users.user_id;
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_lower_email ON users (LOWER(email));
                """)

                await conn.execute("""
                    CREATE SEQUENCE IF NOT EXISTS dev_id_seq START WITH 1 INCREMENT BY 1;
                """)
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS developers (
                        dev_id TEXT PRIMARY KEY DEFAULT ('DEV-' || nextval('dev_id_seq')),
                        username TEXT NOT NULL,
                        role_id INTEGER NOT NULL DEFAULT 3 REFERENCES roles(role_id) ON DELETE RESTRICT,
                        email TEXT NOT NULL CHECK (email ~* '^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$'),
                        hashed_password TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                await conn.execute("""
                    ALTER SEQUENCE dev_id_seq OWNED BY developers.dev_id;
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_developers_lower_email ON developers (LOWER(email));
                """)

                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS model_metrics (
                        id SERIAL PRIMARY KEY,
                        run_id TEXT,
                        model_name TEXT NOT NULL,
                        target_variable TEXT DEFAULT 'water_demand_mld',
                        validation_period TEXT NOT NULL,
                        start_year INT DEFAULT 2017,
                        end_year INT DEFAULT 2025,
                        mae DOUBLE PRECISION NOT NULL,
                        rmse DOUBLE PRECISION NOT NULL,
                        min_rmse DOUBLE PRECISION,
                        max_rmse DOUBLE PRECISION,
                        smape DOUBLE PRECISION NOT NULL,
                        underprediction_pct DOUBLE PRECISION,
                        peak_demand_error DOUBLE PRECISION,
                        r2_score DOUBLE PRECISION,
                        accuracy_diff_pct DOUBLE PRECISION,
                        status TEXT DEFAULT 'ACTIVE',
                        trained_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                    );
                    ALTER TABLE model_metrics DROP CONSTRAINT IF EXISTS model_metrics_model_name_validation_period_key;
                """)

                # Cloud Model Registry: Table and Sequence for M-1, M-2, M-3...
                await conn.execute("""
                    CREATE SEQUENCE IF NOT EXISTS m_id_seq START WITH 1 INCREMENT BY 1;
                    CREATE TABLE IF NOT EXISTS models (
                        m_id TEXT PRIMARY KEY DEFAULT ('M-' || nextval('m_id_seq')),
                        model_name VARCHAR(100) NOT NULL UNIQUE,
                        start_year INT NOT NULL DEFAULT 2017,
                        end_year INT NOT NULL,
                        csv_route TEXT NOT NULL,
                        rf_route TEXT NOT NULL,
                        xgb_route TEXT NOT NULL,
                        arima_route TEXT NOT NULL,
                        extra_trees_route TEXT,
                        manifest_route TEXT NOT NULL,
                        is_active BOOLEAN NOT NULL DEFAULT FALSE,
                        status VARCHAR(30) NOT NULL DEFAULT 'ACTIVE',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        mlflow_run_id TEXT,
                        mlflow_experiment_id TEXT,
                        mlflow_artifact_uri TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_models_is_active ON models (is_active);
                    ALTER TABLE models ADD COLUMN IF NOT EXISTS extra_trees_route TEXT;
                    ALTER TABLE models ADD COLUMN IF NOT EXISTS mlflow_run_id TEXT;
                    ALTER TABLE models ADD COLUMN IF NOT EXISTS mlflow_experiment_id TEXT;
                    ALTER TABLE models ADD COLUMN IF NOT EXISTS mlflow_artifact_uri TEXT;
                """)

                # Password Reset OTP Table for secure self-service password recovery
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS password_reset_otps (
                        id SERIAL PRIMARY KEY,
                        email TEXT NOT NULL,
                        hashed_otp TEXT NOT NULL,
                        attempts INT NOT NULL DEFAULT 0,
                        expires_at TIMESTAMPTZ NOT NULL,
                        is_used BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE INDEX IF NOT EXISTS idx_password_reset_otps_email ON password_reset_otps (LOWER(email));
                    CREATE INDEX IF NOT EXISTS idx_password_reset_otps_active ON password_reset_otps (LOWER(email), is_used);
                """)

                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS ward_yearly_data (
                        "state" TEXT NOT NULL,
                        "district" TEXT NOT NULL,
                        "municipality" TEXT NOT NULL,
                        "ward_id" TEXT NOT NULL,
                        "ward_no" INTEGER NOT NULL,
                        "ward_name" TEXT,
                        "ward_area_km2" DOUBLE PRECISION,
                        "year" INTEGER NOT NULL,
                        "population_total" DOUBLE PRECISION,
                        "households_total" DOUBLE PRECISION,
                        "builtup_area_km2" DOUBLE PRECISION,
                        "builtup_percentage" DOUBLE PRECISION,
                        "water_connections" DOUBLE PRECISION,
                        "water_pipeline_length_km" DOUBLE PRECISION,
                        "sewer_connections" DOUBLE PRECISION,
                        "sewer_pipeline_length_km" DOUBLE PRECISION,
                        "drainage_length_km" DOUBLE PRECISION,
                        "rainfall_mm" DOUBLE PRECISION,
                        "temperature_avg_c" DOUBLE PRECISION,
                        "water_demand_mld" DOUBLE PRECISION,
                        "water_supply_mld" DOUBLE PRECISION,
                        "sewer_demand_mld" DOUBLE PRECISION,
                        "pumping_capacity" DOUBLE PRECISION,
                        "demand_lag_1" DOUBLE PRECISION,
                        "demand_lag_2" DOUBLE PRECISION,
                        "demand_lag_3" DOUBLE PRECISION,
                        "pop_lag_1" DOUBLE PRECISION,
                        "pop_lag_2" DOUBLE PRECISION,
                        "pop_lag_3" DOUBLE PRECISION,
                        "sewer_lag_1" DOUBLE PRECISION,
                        "sewer_lag_2" DOUBLE PRECISION,
                        "sewer_lag_3" DOUBLE PRECISION,
                        "population_growth_1y" DOUBLE PRECISION,
                        "population_growth_3y" DOUBLE PRECISION,
                        "builtup_growth_1y" DOUBLE PRECISION,
                        "builtup_growth_3y" DOUBLE PRECISION,
                        "connection_growth_1y" DOUBLE PRECISION,
                        "network_growth_1y" DOUBLE PRECISION,
                        "lpcd_lag1" DOUBLE PRECISION,
                        "demand_per_km2_lag1" DOUBLE PRECISION,
                        "demand_per_household_lag1" DOUBLE PRECISION,
                        "demand_per_connection_lag1" DOUBLE PRECISION,
                        "network_km_per_1000_people" DOUBLE PRECISION,
                        PRIMARY KEY (state, district, municipality, ward_id, year),
                        FOREIGN KEY (state, district, municipality, ward_id) 
                        REFERENCES wards(state, district, municipality, ward_id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_ward_yearly_hierarchy 
                    ON ward_yearly_data (state, district, municipality, year);
                """)

                # Safely drop legacy unpopulated columns if they still linger
                for col in [
                    "latitude", "longitude", "population_density", "vegetation_area_km2",
                    "vegetation_percentage", "water_area_km2", "water_percentage",
                    "cropland_area_km2", "bareland_area_km2", "ndvi_mean", "urban_expansion_rate",
                    "humidity_percentage", "sewer_coverage_percentage", "water_quality_status",
                    "population_2011", "population_2026", "population_2041", "population_2056",
                    "adjusted_population_2011", "hand_pump_count", "public_tap_count", "oht_count",
                    "oht_total_capacity", "pumping_station_count", "motor_capacity", "pump_operating_hours",
                    "building_count", "building_residential_count", "building_commercial_count",
                    "building_institutional_count", "building_industrial_count", "total_building_area_km2",
                    "average_building_area_km2", "average_floors", "building_density", "parcel_count",
                    "parcel_residential_count", "parcel_commercial_count", "parcel_vacant_count",
                    "total_parcel_area_km2", "average_parcel_area_km2", "vacant_area_km2",
                    "road_length_km", "road_count", "road_density_km_per_km2", "average_road_width_m",
                    "drain_count", "drainage_density", "open_drain_length_km", "closed_drain_length_km",
                    "average_drainage_depth_m", "lake_count", "lake_area_km2", "pond_count",
                    "pond_area_km2", "river_count", "river_area_km2", "water_count",
                    "water_body_area_km2", "water_body_density", "year_index",
                    "water_quality_status_Satisfactory (Potable)", "water_demand_growth_lag1"
                ]:
                    try:
                        await conn.execute(f'ALTER TABLE ward_yearly_data DROP COLUMN IF EXISTS "{col}";')
                    except Exception:
                        pass

                # 2. Seed roles from .env
                await self._seed_roles_from_env(conn)

                # 3. Seed developers from .env
                await self._seed_developers_from_env(conn, force_seed=force_seed)

                # 4. Check users table: reset sequence if empty (no users seeded)
                user_count_row = await conn.fetchrow("SELECT COUNT(*) AS cnt FROM users;")
                user_count = user_count_row["cnt"] if user_count_row else 0
                if user_count == 0:
                    await conn.execute("ALTER SEQUENCE user_id_seq RESTART WITH 1;")
                    logger.info("users table is empty — sequence reset to start at SUDF-1.")

                # 4b. Check models table: reset sequence if empty
                model_count_row = await conn.fetchrow("SELECT COUNT(*) AS cnt FROM models;")
                model_count = model_count_row["cnt"] if model_count_row else 0
                if model_count == 0:
                    try:
                        await conn.execute("ALTER SEQUENCE m_id_seq RESTART WITH 1;")
                        logger.info("models table is empty — sequence reset to start at M-1.")
                    except Exception as seq_err:
                        logger.warning(f"Could not reset m_id_seq: {seq_err}")

                # 5. Seed wards from GeoJSON if empty or forced
                await self._seed_wards_from_geojson(conn, force_seed=force_seed)

                # 6. Seed ward_yearly_data from CSV if empty or forced
                await self._seed_ward_yearly_data_from_csv(conn, force_seed=force_seed)

                logger.info("Supabase database provisioning & verification completed successfully.")
                return {"status": "SUCCESS", "message": "Database provisioned cleanly without legacy JSON files."}
            except Exception as e:
                logger.error(f"Error during database initialization: {e}", exc_info=True)
                raise

    async def _seed_roles_from_env(self, conn):
        """Seeds roles from DEFAULT_ROLES environment variable."""
        default_roles_env = os.getenv("DEFAULT_ROLES")
        if not default_roles_env:
            default_roles_env = '[{"role_id":1,"role":"Commissioner","permissions":{"can_view_all":true}},{"role_id":2,"role":"Executive Engineer","permissions":{"can_view_all":true}},{"role_id":3,"role":"Developer","permissions":{"can_manage_users":true,"can_delete_users":true}}]'

        try:
            parsed = json.loads(default_roles_env)
            for item in parsed:
                r_id = int(item["role_id"])
                r_name = str(item["role"]).strip()
                r_perms = json.dumps(item.get("permissions", {}))
                await conn.execute("""
                    INSERT INTO roles (role_id, role, permissions)
                    VALUES ($1, $2, $3::jsonb)
                    ON CONFLICT (role_id) DO UPDATE SET
                        role = EXCLUDED.role,
                        permissions = EXCLUDED.permissions;
                """, r_id, r_name, r_perms)
            logger.info("Roles verified/seeded from .env DEFAULT_ROLES.")
        except Exception as err:
            logger.error(f"Failed to seed roles from .env: {err}")

    async def _seed_developers_from_env(self, conn, force_seed: bool = False):
        """Seeds developer accounts (DEV-1, DEV-2, ...) from DEFAULT_DEVELOPERS when table is empty."""
        dev_count_row = await conn.fetchrow("SELECT COUNT(*) AS cnt FROM developers;")
        dev_count = dev_count_row["cnt"] if dev_count_row else 0
        if dev_count == 0:
            await conn.execute("ALTER SEQUENCE dev_id_seq RESTART WITH 1;")
            logger.info("developers table is empty — dev_id_seq reset to 1.")
        elif not force_seed:
            return

        default_devs_env = os.getenv("DEFAULT_DEVELOPERS")
        if not default_devs_env:
            return

        email_regex = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
        devs_to_insert = []
        for item in default_devs_env.split(","):
            parts = [p.strip() for p in item.split(":")]
            if len(parts) == 3:
                uname, mail, plain_pwd = parts
            elif len(parts) == 4:
                uname, _, mail, plain_pwd = parts
            else:
                continue

            mail = mail.strip().lower()
            if not re.match(email_regex, mail):
                logger.error(f"Invalid email format: '{mail}' for developer '{uname}'. Skipping.")
                continue
            is_valid, error_msg = validate_password_strength(plain_pwd)
            if not is_valid:
                logger.error(f"Developer '{uname}' has an invalid password: {error_msg}")
                continue

            exists = await conn.fetchrow("SELECT 1 FROM developers WHERE LOWER(email) = $1;", mail)
            if exists:
                continue

            hashed = await asyncio.to_thread(_hash_password_sync, plain_pwd)
            devs_to_insert.append((uname, 3, mail, hashed))

        if devs_to_insert:
            await conn.executemany(
                "INSERT INTO developers (username, role_id, email, hashed_password) VALUES ($1, $2, $3, $4);",
                devs_to_insert,
            )
            logger.info(f"Seeded {len(devs_to_insert)} developer account(s) into developers.")

    async def _seed_wards_from_geojson(self, conn, force_seed: bool = False):
        """Seeds 64 wards from data/mtmc_64_wards.geojson with spatial boundary WKT and centroids."""
        ward_count_row = await conn.fetchrow("SELECT COUNT(*) AS cnt FROM wards;")
        ward_count = ward_count_row["cnt"] if ward_count_row else 0
        if ward_count >= 64 and not force_seed:
            logger.info(f"wards table already populated ({ward_count} wards present). Skipping seed.")
            return

        geojson_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "mtmc_64_wards.geojson"))
        if not os.path.exists(geojson_path):
            logger.warning(f"GeoJSON file not found at: {geojson_path}. Skipping wards seed.")
            return

        try:
            with open(geojson_path, "r", encoding="utf-8") as f:
                geojson_data = json.load(f)

            wards_to_insert = []
            for feature in geojson_data.get("features", []):
                props = feature.get("properties", {})
                geom_dict = feature.get("geometry", {})
                geom_shape = shape(geom_dict)
                centroid = geom_shape.centroid

                state = str(props.get("State") or props.get("state") )
                district = str(props.get("District") or props.get("district"))
                municipality = str(props.get("Municipality") or props.get("municipality"))
                ward_id = str(props.get("ward_id") or f"Ward {props.get('ward_no')}: {props.get('ward_name')}")
                ward_no = int(props.get("ward_no", 0))
                ward_name = str(props.get("ward_name", ""))
                ward_area = float(props.get("ward_area_km2", geom_shape.area))
                wkt_str = geom_shape.wkt

                wards_to_insert.append((
                    state,
                    district,
                    municipality,
                    ward_id,
                    ward_no,
                    ward_name,
                    float(centroid.y),
                    float(centroid.x),
                    ward_area,
                    wkt_str
                ))

            if wards_to_insert:
                await conn.executemany("""
                    INSERT INTO wards (state, district, municipality,ward_id, ward_no, ward_name, latitude, longitude, ward_area_km2, boundary_wkt)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    ON CONFLICT (state, district, municipality, ward_id) DO UPDATE SET
                        ward_no = EXCLUDED.ward_no,
                        ward_name = EXCLUDED.ward_name,
                        latitude = EXCLUDED.latitude,
                        longitude = EXCLUDED.longitude,
                        ward_area_km2 = EXCLUDED.ward_area_km2,
                        boundary_wkt = EXCLUDED.boundary_wkt;
                """, wards_to_insert)
                logger.info(f"Successfully seeded {len(wards_to_insert)} wards from {os.path.basename(geojson_path)}.")
        except Exception as err:
            logger.error(f"Failed to seed wards from GeoJSON: {err}", exc_info=True)

    async def _seed_ward_yearly_data_from_csv(self, conn, force_seed: bool = False):
        """Seeds 576 historical telemetry records (2017-2025) directly from data/processed/processed_data.csv."""
        count_row = await conn.fetchrow("SELECT COUNT(*) AS cnt FROM ward_yearly_data;")
        yearly_count = count_row["cnt"] if count_row else 0
        if yearly_count >= 576 and not force_seed:
            logger.info(f"ward_yearly_data table already populated ({yearly_count} rows present). Skipping seed.")
            return

        csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "processed_data.csv"))
        if not os.path.exists(csv_path):
            logger.warning(f"Historical telemetry CSV not found at: {csv_path}. Skipping ward_yearly_data seed.")
            return

        try:
            df = await asyncio.to_thread(pd.read_csv, csv_path)
            # Filter strictly to historical observations (dynamically up to max year present in CSV)
            max_csv_year = int(df["year"].max()) if "year" in df.columns and not df.empty else 2025
            hist_df = df[df["year"] <= max_csv_year].copy()
            hist_df.columns = [c.lower() for c in hist_df.columns]
            if hist_df.empty:
                logger.warning(f"No telemetry records found in CSV up to year {max_csv_year}.")
                return

            # Discover column intersection with PostgreSQL table
            table_col_rows = await conn.fetch("""
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'ward_yearly_data';
            """)
            table_cols = [r["column_name"] for r in table_col_rows]
            matched_cols = [c for c in table_cols if c in hist_df.columns]

            col_str = ", ".join([f'"{c}"' for c in matched_cols])
            val_str = ", ".join([f"${i + 1}" for i in range(len(matched_cols))])

            update_cols = [c for c in matched_cols if c not in ('state', 'district', 'municipality', 'ward_id', 'year')]
            set_str = ", ".join([f'"{c}" = EXCLUDED."{c}"' for c in update_cols])
            insert_query = f"""
                INSERT INTO ward_yearly_data ({col_str})
                VALUES ({val_str})
                ON CONFLICT (state, district, municipality, ward_id, year) DO UPDATE SET {set_str};
            """

            # Clean and sanitize float/int values
            clean_records = hist_df[matched_cols].where(pd.notnull(hist_df[matched_cols]), None).to_dict(orient="records")
            batch_data = [tuple(r.get(c) for c in matched_cols) for r in clean_records]

            await conn.executemany(insert_query, batch_data)
            logger.info(f"Successfully seeded {len(batch_data)} historical telemetry records from {os.path.basename(csv_path)}.")
        except Exception as err:
            logger.error(f"Failed to seed ward_yearly_data from CSV: {err}", exc_info=True)
