from pydantic import BaseModel, Field, EmailStr, model_validator, field_validator, ConfigDict
from typing import List, Dict, Any, Optional

class LocationHierarchyFilter(BaseModel):
    """
    Unified Pan-India spatial query schema.
    Covers state, district, municipality, and ward_id without temporal year.
    Enforces strict hierarchical drill-down order: State -> District -> Municipality -> Ward.
    """
    state: Optional[str] = Field(default=None, description="Indian State name (e.g. AndhraPradesh, Maharashtra, Karnataka)")
    district: Optional[str] = Field(default=None, description="District name (e.g. Guntur, Pune, Bengaluru Urban)")
    municipality: Optional[str] = Field(default=None, description="Municipality / Urban Local Body name (e.g. Mangalagiri-Tadepalli, PMC)")
    ward_id: Optional[str] = Field(default=None, description="Ward identifier or name (optional)")

    @field_validator("state", "district", "municipality", "ward_id", mode="before")
    def clean_text(cls, v):
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                return None
            return cleaned
        return v

    @model_validator(mode="after")
    def enforce_hierarchy_order(self):
        # 1. District requires State
        if self.district and not self.state:
            raise ValueError("Hierarchical violation: 'district' cannot be queried without providing 'state' first.")
        
        # 2. Municipality requires District and State
        if self.municipality and not (self.state and self.district):
            raise ValueError("Hierarchical violation: 'municipality' requires both 'state' and 'district'.")
        
        # 3. Ward ID requires Municipality, District, and State
        if self.ward_id and not (self.state and self.district and self.municipality):
            raise ValueError("Hierarchical violation: 'ward_id' requires 'state', 'district', and 'municipality'.")

        return self


class TemporalLocationHierarchyFilter(LocationHierarchyFilter):
    """
    Geographic Hierarchy Schema with Temporal 'year' filter.
    Used for telemetry, drainage, weather, land cover, and yearly ward details.
    """
    year: Optional[int] = Field(default=None, ge=2017, le=2050, description="Specific historical or projection year (optional)")

    @model_validator(mode="after")
    def enforce_temporal_hierarchy_order(self):
        super().enforce_hierarchy_order()
        # Year requires at least State (no year-only queries allowed)
        if self.year and not self.state:
            raise ValueError("Hierarchical violation: 'year' filter requires at least 'state' to be specified first.")

        return self


class FeatureContribution(BaseModel):
    feature: str
    contribution_mld: float
    percentage: float
    description: str

class SeasonalForecast(BaseModel):
    month: str
    month_num: int
    demand_mld: float
    rainfall_mm: float
    temperature_c: float
    seasonal_factor: float

class ForecastRequest(BaseModel):
    ward_id: str = Field(..., json_schema_extra={"example": "Ward 23: Nowluru-1"})
    year_start: Optional[int] = Field(default=None, ge=1900, le=2099, description="Forecast start year. Defaults dynamically to latest_db_year + 1.")
    year_end: Optional[int] = Field(default=None, ge=1900, le=2099, description="Forecast end year. Defaults dynamically to latest_db_year + horizon.")
    annual_building_growth_pct: Optional[float] = Field(default=None, ge=0.0, le=50.0, description="Optional what-if building growth rate (%). If omitted, dynamically calculated via historical compound growth formula.")
    simulation_mode: bool = Field(default=False, description="Set to true to return predicted forecast values when AI models are mock-simulated.")
    pop_growth_delta_pct: Optional[float] = Field(default=0.0, description="What-if population growth delta percentage (e.g. +2.5 for 2.5% faster growth)")
    new_connections: Optional[int] = Field(default=0, description="What-if additional household connections")
    target_lpcd: Optional[float] = Field(default=135.0, description="Target per capita supply norm (LPCD)")

class ForecastInterval(BaseModel):
    year: int
    predicted_mld: float
    lower_bound_mld: float
    upper_bound_mld: float
    confidence_pct: float
    xgb_mld: Optional[float] = None
    arima_mld: Optional[float] = None
    rf_mld: Optional[float] = None
    required_supply_mld: Optional[float] = None

class ForecastResponse(BaseModel):
    ward_id: str
    utility: str
    status: str # "NOT_CONNECTED" or "SIMULATED" or "ACTIVE"
    message: str
    baseline_2025_mld: float = 0.0
    forecasts: List[ForecastInterval] = []
    feature_contributions: List[FeatureContribution] = []
    seasonal_forecasts: List[SeasonalForecast] = []


class UnifiedForecastRequest(BaseModel):
    state: str = Field(..., description="Indian State name (e.g. AndhraPradesh, Maharashtra)")
    district: str = Field(..., description="District name (e.g. Guntur, Pune)")
    municipality: str = Field(..., description="Municipality / Urban Local Body name (e.g. Mangalagiri-Tadepalli, PMC)")
    ward_id: str = Field(..., json_schema_extra={"example": "Ward 1: Rajarajeswari Nagar"})
    year_start: Optional[int] = Field(default=None, ge=1900, le=2099, description="Forecast start year. Defaults dynamically to latest_db_year + 1.")
    year_end: Optional[int] = Field(default=None, ge=1900, le=2099, description="Forecast end year. Defaults dynamically to latest_db_year + horizon.")
    utility_sector: str = Field(..., description="Target utility sector: 'water demand' or 'water sewage'", json_schema_extra={"example": "water demand"})

    @field_validator("state", "district", "municipality", mode="before")
    def clean_text(cls, v):
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("Location fields cannot be empty.")
            return cleaned
        return v

    @model_validator(mode="after")
    def validate_request(self):
        if self.year_start is not None and self.year_end is not None:
            if self.year_start > self.year_end:
                raise ValueError(f"year_start ({self.year_start}) cannot be greater than year_end ({self.year_end}).")

        sector_norm = self.utility_sector.strip().lower().replace("_", " ")
        if sector_norm in ("water demand", "water", "demand"):
            self.utility_sector = "water demand"
        elif sector_norm in ("water sewage", "sewage", "sewer", "water sewer", "waste water", "wastewater"):
            self.utility_sector = "water sewage"
        else:
            raise ValueError(f"Invalid utility_sector '{self.utility_sector}'. Allowed values are: 'water demand' (or 'water', 'demand'), 'water sewage' (or 'sewage', 'sewer').")

        return self


class ModelBreakdown(BaseModel):
    random_forest_mld: float
    xgboost_mld: float
    arima_mld: float
    ensemble_mld: float


class YearlyForecastItem(BaseModel):
    year: int

    # Outcome 1: Population & Demographics
    population_total: int
    households_total: int

    # Outcome 2: Water Demand (MLD) - Populated when utility_sector is 'water demand'
    water_demand_mld: Optional[float] = None
    water_lower_bound_mld: Optional[float] = None
    water_upper_bound_mld: Optional[float] = None
    water_model_breakdown: Optional[ModelBreakdown] = None

    # Outcome 3: Sewer Demand / Discharge (MLD) - Populated when utility_sector is 'water sewage'
    sewer_demand_mld: Optional[float] = None
    sewer_lower_bound_mld: Optional[float] = None
    sewer_upper_bound_mld: Optional[float] = None
    sewer_model_breakdown: Optional[ModelBreakdown] = None

    # Projected Infrastructure Drivers
    projected_features: Dict[str, Any]


class WardForecastGroup(BaseModel):
    ward_id: str
    ward_no: Optional[int] = None
    ward_name: Optional[str] = None
    forecasts: List[YearlyForecastItem]


class UnifiedForecastResponse(BaseModel):
    ward_id: str
    utility_sector: str
    ward_no: Optional[int] = None
    ward_name: Optional[str] = None
    year_start: int
    year_end: int
    total_years_projected: int
    total_wards: Optional[int] = None
    # Present for single ward requests
    forecasts: Optional[List[YearlyForecastItem]] = None
    # Present for AllWards requests
    wards: Optional[List[WardForecastGroup]] = None


class LandCoverItem(BaseModel):
    ward_id: str
    ward_no: int
    ward_name: str
    year: int
    builtup_area_km2: float
    builtup_pct: float
    veg_area_km2: float
    vegetation_pct: float
    water_area_km2: float
    water_pct: float
    cropland_pct: float
    bareland_pct: float
    urban_expansion_rate: float
    population_total: int
    households_total: int
    water_demand_mld: float
    water_supply_mld: float
    sewer_demand_mld: float
    building_count: int
    building_residential_count: int
    building_commercial_count: int
    building_industrial_count: int


class WeatherYearItem(BaseModel):
    year: int
    average_annual_rainfall_mm: float
    avg_temperature_c: float
    avg_humidity_percentage: float
    heavy_runoff_warnings: List[Dict[str, Any]] = []


class WeatherResponse(BaseModel):
    year: int
    average_annual_rainfall_mm: float
    avg_temperature_c: float
    avg_humidity_percentage: float
    heavy_runoff_warnings: List[Dict[str, Any]] = []
    historical_trends: List[WeatherYearItem] = []


class SettingsUpdateRequest(BaseModel):
    user_id: Optional[str] = "commissioner"
    email_notifications: bool = True
    sms_alerts: bool = True
    push_notifications: bool = True
    critical_alerts: bool = True
    maintenance_reminders: bool = True
    session_timeout_hours: int = Field(default=8, ge=1, le=72)
    max_login_attempts: int = Field(default=5, ge=1, le=20)
    api_key_expiry_days: int = Field(default=90, ge=1, le=365)
    two_factor_auth: bool = False

class ChangePasswordRequest(BaseModel):
    user_id: Optional[str] = "commissioner"
    current_password: str
    new_password: str

class RequestOtpRequest(BaseModel):
    email: EmailStr

class ConfirmResetPasswordRequest(BaseModel):
    email: EmailStr
    otp: str = Field(..., min_length=6, max_length=6, description="6-digit verification OTP")
    new_password: str = Field(..., min_length=8, description="New strong password")

class AuthMessageResponse(BaseModel):
    status: str
    message: str

# Integrated analytical engine schemas
class ModelMetricOut(BaseModel):
    id: Optional[int] = None
    model_name: str
    target_variable: Optional[str] = None
    validation_period: str
    mae: float
    rmse: float
    smape: float
    underprediction_pct: Optional[float] = None
    peak_demand_error: Optional[float] = None
    r2_score: Optional[float] = None

class ForecastOutputModel(BaseModel):
    id: Optional[int] = None
    ward_id: str
    ward_no: Optional[int] = None
    year: int
    scenario: str
    model_version: str
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    simulated_population: Optional[float] = None
    simulated_supply_deficit: Optional[float] = None
    development_intensity: Optional[float] = None
    development_shock: Optional[int] = None
    network_status: Optional[str] = None
    xgb_mld: Optional[float] = None
    rf_mld: Optional[float] = None
    arima_mld: Optional[float] = None

class ScenarioSimulationRequest(BaseModel):
    pop_growth_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    lpcd: float = Field(default=135.0, ge=30.0, le=500.0)
    nrw: float = Field(default=0.20, ge=0.0, le=0.95)
    water_reuse: float = Field(default=0.0, ge=0.0, le=0.95)
    ward_id: Optional[str] = None

class SystemDynamicsOutput(BaseModel):
    ward_id: str
    ward_no: int
    year: int
    population_stock: float
    housing_stock: float
    pipeline_stock: float
    total_demand: float
    required_supply: float
    available_supply: float
    shortage_deficit: float
    water_reuse: float
    nrw: float
    migration_multiplier: float
    sewage_generation: Optional[float] = None
    sewered_flow: Optional[float] = None
    reusable_water: Optional[float] = None

class RecommendationOut(BaseModel):
    id: str
    ward_id: str
    ward_no: int
    ward_name: str
    target_year: int
    category: str
    problem: str
    evidence: str
    severity: str
    recommended_action: str
    expected_impact: str
    estimated_budget_lakhs: Optional[float] = None
    urgency_window: Optional[str] = None

class IntelligenceSummaryOut(BaseModel):
    base_demand_2030_mld: float
    p90_demand_2030_mld: float
    current_supply_2025_mld: float
    potential_deficit_2030_mld: float
    best_model_name: str
    model_accuracy_smape: float
    data_coverage_years: str
    forecast_horizon_years: str
    data_readiness_level: int
    active_scenarios_count: int

# ==========================================
# Authentication & JWT Token Schemas
# ==========================================

class LoginRequest(BaseModel):
    """Payload sent by user to log in."""
    email: EmailStr
    password: str

class LoginResponse(BaseModel):
    """Returned on successful login with both tokens."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"

class RefreshTokenRequest(BaseModel):
    """Payload sent to renew an expired access token."""
    refresh_token: str

class RefreshTokenResponse(BaseModel):
    """Returned when access token is renewed."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"

class CreateAccountRequest(BaseModel):
    """Payload sent by Developer to create a new user account."""
    username: str
    role_id: int
    email: EmailStr
    password: str

class CreatedUserOut(BaseModel):
    user_id: str
    username: str
    role_id: int
    email: str
    created_at: str

class CreateAccountResponse(BaseModel):
    status: str = "SUCCESS"
    message: str
    user: CreatedUserOut

class CreateRoleRequest(BaseModel):
    role_id: int
    role: str
    permissions: Dict[str, Any] = {
        "can_view_all": True,
        "can_edit_settings": False,
        "can_retrain_models": False,
        "can_export_reports": True,
        "can_trigger_shocks": False,
        "can_manage_users": False,
        "can_manage_roles": False,
        "can_delete_users":False,
        "can_delete_roles":False
    }

class CreatedRoleOut(BaseModel):
    role_id: int
    role:str
    permissions: Dict[str, Any]

class CreateRoleResponse(BaseModel):
    status: str = "SUCCESS"
    message: str
    role: CreatedRoleOut


class DeleteUsersRequest(BaseModel):
    """Payload sent strictly by Developer (role_id: 3) to delete one or multiple users."""
    user_id: Optional[str] = Field(default=None, description="Single user_id to delete (e.g. 'SUDF-4').")
    user_ids: Optional[List[str]] = Field(default=None, description="List of user_ids to delete in bulk.")

    def resolved_user_ids(self) -> List[str]:
        raw: List[str] = []
        if self.user_id:
            raw.append(self.user_id)
        if self.user_ids:
            raw.extend(self.user_ids)
        seen = set()
        cleaned: List[str] = []
        for item in raw:
            uid = str(item).strip()
            if uid and uid not in seen:
                seen.add(uid)
                cleaned.append(uid)
        return cleaned


class DeleteUsersResponse(BaseModel):
    status: str = "SUCCESS"
    message: str
    deleted_count: int
    deleted_user_ids: List[str]
    not_found_user_ids: List[str] = []


class AuthMeResponse(BaseModel):
    user_id: str
    email: str
    role_id: int
    role: str


# =====================================================================
# Pipeline Length Forecasting Schemas (Water & Sewerage Networks)
# =====================================================================

class PipelineLengthForecastRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: str = Field(..., description="Indian State name (e.g. AndhraPradesh)")
    district: str = Field(..., description="District name (e.g. Guntur)")
    municipality: str = Field(..., description="Municipality name (e.g. Mangalagiri-Tadepalli)")
    ward_id: str = Field(..., description="Specific ward identifier or 'AllWards'")
    year_start: Optional[int] = Field(default=None, ge=1900, le=2099, description="Forecast start year. Defaults dynamically to latest_db_year + 1.")
    year_end: Optional[int] = Field(default=None, ge=1900, le=2099, description="Forecast end year. Defaults dynamically to latest_db_year + horizon.")

    @field_validator("state", "district", "municipality", "ward_id", mode="before")
    def clean_strings(cls, v):
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("Location hierarchy fields cannot be empty.")
            return cleaned
        return v


class SimpleYearlyPipelineItem(BaseModel):
    year: int
    water_pipeline_length_km: float
    sewer_pipeline_length_km: float


class YearlyPipelineItem(BaseModel):
    year: int
    water_pipeline_length_km: float
    sewer_pipeline_length_km: float
    projected_features: Optional[Dict[str, Any]] = None


class WardPipelineGroup(BaseModel):
    ward_id: str
    ward_no: Optional[int] = None
    ward_name: Optional[str] = None
    forecasts: List[YearlyPipelineItem]


class PipelineLengthForecastResponse(BaseModel):
    state: str
    district: str
    municipality: str
    ward_id: str
    ward_no: Optional[int] = None
    ward_name: Optional[str] = None
    model_name: str = "Extra Trees Regressor (Pipeline)"
    year_start: int
    year_end: int
    total_years_projected: int
    total_wards: Optional[int] = None
    forecasts: Optional[List[YearlyPipelineItem]] = None
    wards: Optional[List[WardPipelineGroup]] = None


