from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class ChatContext(BaseModel):
    current_tab: Optional[str] = Field(default="dashboard", description="Current active route/tab in application")
    selected_ward: Optional[str] = Field(default=None, description="Currently selected ward_id (e.g., 'WARD_07' or 'Ward 7')")
    selected_year: Optional[int] = Field(default=None, description="Currently selected analysis year. Defaults dynamically to latest available year if omitted.")
    selected_municipality: Optional[str] = Field(default="none", description="Active municipality filter scope ('tadepalli', 'mangalagiri', or 'none')")
    focused_gap: Optional[Dict[str, Any]] = Field(default=None, description="Currently focused infrastructure gap data")
    active_filters: Optional[Dict[str, Any]] = Field(default=None, description="Active view or scenario filters")

class ChatSource(BaseModel):
    title: str = Field(description="Name of the application data source or document section")
    module: str = Field(description="Associated application module or RAG document")
    detail: Optional[str] = Field(default=None, description="Specific metrics or key reference")

class NavTarget(BaseModel):
    tab: str = Field(description="Target module ID to navigate to (e.g., 'ward-intel', 'flood-risk', 'forecasting')")
    ward_id: Optional[str] = Field(default=None, description="Optional ward_id to select upon navigation")
    label: Optional[str] = Field(default=None, description="Human-readable label for navigation action button")

class ChatMessage(BaseModel):
    role: str = Field(description="'user' or 'assistant' or 'system'")
    content: str = Field(description="Textual message content")
    timestamp: Optional[str] = Field(default=None, description="ISO timestamp")
    sources: Optional[List[ChatSource]] = Field(default=None, description="Source references")
    nav_target: Optional[NavTarget] = Field(default=None, description="Optional navigation payload")
    suggested_actions: Optional[List[str]] = Field(default=None, description="Follow-up suggested prompt pills")

class ChatRequest(BaseModel):
    message: str = Field(description="User prompt / question")
    session_id: Optional[str] = Field(default=None, description="Session ID for chat history persistence")
    history: Optional[List[ChatMessage]] = Field(default=[], description="Previous conversation turns")
    context: Optional[ChatContext] = Field(default_factory=ChatContext, description="Page-aware context from frontend")

class ChatResponse(BaseModel):
    session_id: str = Field(description="Chat session identifier")
    message: ChatMessage = Field(description="Assistant response message")
    status: str = Field(default="SUCCESS", description="Execution status")
    intent: Optional[str] = Field(default="GENERAL_QUERY", description="Detected intent category")
    tool_called: Optional[str] = Field(default=None, description="Application tool or service executed")


class ChatApiRequest(BaseModel):
    message: str = Field(description="User prompt / question")


class ChatApiMessage(BaseModel):
    role: str = Field(description="'user' or 'assistant' or 'system'")
    content: str = Field(description="Textual message content")
    timestamp: Optional[str] = Field(default=None, description="ISO timestamp")
    suggested_actions: Optional[List[str]] = Field(default=None, description="Follow-up suggested prompt pills")


class ChatApiResponse(BaseModel):
    message: ChatApiMessage = Field(description="Assistant response message")
    status: str = Field(default="SUCCESS", description="Execution status")
    intent: Optional[str] = Field(default="GENERAL_QUERY", description="Detected intent category")
    tool_called: Optional[str] = Field(default=None, description="Application tool or service executed")
