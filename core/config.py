import os
from typing import Optional
from pydantic import BaseModel
from dotenv import load_dotenv

# Base paths computed dynamically relative to Application root
_core_dir: str = os.path.dirname(os.path.abspath(__file__))
_backend_dir: str = os.path.abspath(os.path.join(_core_dir, ".."))
_application_dir: str = os.path.abspath(os.path.join(_backend_dir, ".."))

# Load environment variables explicitly from backend/.env or application/.env
for _env_cand in [
    os.path.join(_backend_dir, ".env"),
    os.path.join(_application_dir, ".env"),
    os.path.join(os.getcwd(), ".env"),
    os.path.join(os.getcwd(), "backend", ".env")
]:
    if os.path.exists(_env_cand):
        load_dotenv(_env_cand, override=True)

class Settings(BaseModel):
    PROJECT_NAME: str = "GeoUtilityAI Civic Utilities API"
    VERSION: str = "2.0.0"
    API_V1_STR: str = "/api"

    BACKEND_DIR: str = _backend_dir
    APPLICATION_DIR: str = _application_dir
    DATA_DIR: str = os.path.abspath(os.path.join(BACKEND_DIR, "data"))
    MODELS_DIR: str = os.path.join(DATA_DIR, "models")
    DATA_PROCESSED_DIR: str = os.path.join(DATA_DIR, "processed")

    # Primary SQLite Database path (used as default or offline fallback)
    DB_PATH: str = os.getenv("DB_PATH", os.path.join(DATA_DIR, "geo_utility.db"))

    # Supabase PostgreSQL & Cloud Connection Configuration
    SUPABASE_URL: Optional[str] = os.getenv("SUPABASE_URL", os.getenv("VITE_SUPABASE_URL"))
    SUPABASE_KEY: Optional[str] = os.getenv("SUPABASE_KEY", os.getenv("SUPABASE_SERVICE_ROLE_KEY", os.getenv("VITE_SUPABASE_ANON_KEY")))
    SUPABASE_JWT_SECRET: Optional[str] = os.getenv("SUPABASE_JWT_SECRET")
    SUPABASE_DB_URL: Optional[str] = os.getenv("SUPABASE_DB_URL", os.getenv("DATABASE_URL"))

    # S3 / Cloud Object Storage Model Registry Configuration
    AWS_ACCESS_KEY_ID: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = os.getenv("AWS_REGION", "ap-south-1")
    S3_BUCKET_NAME: str = os.getenv("S3_BUCKET_NAME", "apsudf-model-registry")
    S3_ENDPOINT_URL: Optional[str] = os.getenv("S3_ENDPOINT_URL")
    MODEL_DEFAULT_START_YEAR: int = int(os.getenv("MODEL_DEFAULT_START_YEAR", "2017"))

    # MLflow Tracking & Artifact Configuration
    MLFLOW_SCHEMA: str = os.getenv("MLFLOW_SCHEMA", "mlflow")
    MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "MTMC_Civic_Utilities_Demand_Forecasting")
    MLFLOW_ARTIFACT_LOCATION: str = os.getenv("MLFLOW_ARTIFACT_LOCATION", f"s3://{os.getenv('S3_BUCKET_NAME', 'apsudf')}/models")

    # ZeptoMail Transactional Email Configuration
    ZEPTOMAIL_URL: str = os.getenv("ZEPTOMAIL_URL", "https://api.zeptomail.in/v1.1/email")
    ZEPTOMAIL_SEND_MAIL_TOKEN: Optional[str] = os.getenv("ZEPTOMAIL_SEND_MAIL_TOKEN")
    ZEPTOMAIL_FROM_EMAIL: str = os.getenv("ZEPTOMAIL_FROM_EMAIL", "noreply@apsudf.gov.in")
    ZEPTOMAIL_FROM_NAME: str = os.getenv("ZEPTOMAIL_FROM_NAME", "MTMC Civic Utilities Platform")
    OTP_EXPIRE_MINUTES: int = int(os.getenv("OTP_EXPIRE_MINUTES", "10"))

    # CivicAI Assistant (Google Gemini LLM + Live Tool Calling)
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Raw master dataset path (fallback if needed)
    RAW_DATASET_PATH: str = os.getenv(
        "RAW_DATASET_PATH",
        os.path.join(DATA_PROCESSED_DIR, "processed_data.csv")
        if os.path.exists(os.path.join(DATA_PROCESSED_DIR, "processed_data.csv"))
        else os.path.join(APPLICATION_DIR, "..", "Version 2", "Version 2", "master_dataset_bygovt.csv")
    )

    # Forecasting & Simulation Rolling Horizon parameters
    BASE_TELEMETRY_YEAR: int = int(os.getenv("BASE_TELEMETRY_YEAR", "2025"))
    SIMULATION_HORIZON_YEARS: int = max(1, min(int(os.getenv("SIMULATION_HORIZON_YEARS", "15")), 50))
    # Offline fallback horizon (live runtime services dynamically query db_manager.get_simulation_years())
    FORECAST_YEARS: list = list(range(BASE_TELEMETRY_YEAR + 1, BASE_TELEMETRY_YEAR + 1 + SIMULATION_HORIZON_YEARS))
    MONTE_CARLO_ITERATIONS: int = int(os.getenv("MONTE_CARLO_ITERATIONS", "1000"))
    SHOCK_THRESHOLD: float = float(os.getenv("SHOCK_THRESHOLD", "2.0"))
    
    # JWT Configuration
    JWT_SECRET: str = os.getenv("JWT_SECRET")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "15"))
    REFRESH_TOKEN_EXPIRE_DAYS: int = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

    # Engineering & CPHEEO Benchmark Parameters
    CPHEEO_WATER_DEMAND_LPCD: float = 135.0   # CPHEEO normative per-capita daily water demand (LPCD)
    SEWAGE_RETURN_FACTOR: float = 0.80        # CPHEEO standard sewage return factor (80% of supplied water)
    DEFAULT_NRW_FRACTION: float = 0.20        # Default Non-Revenue Water transmission loss fraction (20%)
    PEAKING_FACTOR: float = 1.08              # Normative peak-day hydraulic multiplier (for peak infrastructure sizing only)
    SEWER_SAFETY_BUFFER: float = 1.05         # CPHEEO safety margin on sewer trunkline capacity sizing

settings = Settings()

# Ensure necessary directories exist
os.makedirs(settings.DATA_DIR, exist_ok=True)
os.makedirs(settings.DATA_PROCESSED_DIR, exist_ok=True)
os.makedirs(settings.MODELS_DIR, exist_ok=True)
