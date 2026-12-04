import os
from typing import Optional
import httpx
from database.db_manager import DatabaseManager
from services.gis import GISEngine
from services.forecasting import ForecastingEngine
from services.recommendations import RecommendationEngine
from services.system_dynamics import SystemDynamicsEngine
from services.chatbot import MunicipalAIOrchestrator
from services.data_engine import DataEngine
from mlops.pipeline import RetrainingPipeline
from mlops.versioning import model_version_manager

# Initialize shared database manager singleton (pool opened in main.py lifespan)
db_manager = DatabaseManager()

# Shared httpx.AsyncClient reference (created & closed in main.py lifespan)
http_client: Optional[httpx.AsyncClient] = None

# Initialize shared engines with the single db_manager
forecasting_engine = ForecastingEngine(db_manager=db_manager)
db_manager.set_forecast_provider(forecasting_engine)

gis_engine = GISEngine(db_manager=db_manager)
rec_engine = RecommendationEngine(db_manager=db_manager)
sd_engine = SystemDynamicsEngine(db_manager=db_manager)
data_engine = DataEngine(db_manager=db_manager, forecasting_engine=forecasting_engine, sd_engine=sd_engine)

# Initialize dedicated MLOps Retraining Pipeline orchestrator
retraining_pipeline = RetrainingPipeline(
    db_manager=db_manager,
    forecasting_engine=forecasting_engine,
    sd_engine=sd_engine
)

# App root directory for chatbot RAG documents
current_dir = os.path.dirname(os.path.abspath(__file__))
app_root_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
chat_orchestrator = MunicipalAIOrchestrator(
    db_manager=db_manager,
    root_dir=app_root_dir,
    forecasting_engine=forecasting_engine,
    sd_engine=sd_engine,
    rec_engine=rec_engine,
    data_engine=data_engine,
)
