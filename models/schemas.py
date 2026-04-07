from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional
from datetime import datetime
import uuid


class AgentRole(str, Enum):
    SUPERVISOR = "supervisor"
    RESEARCH = "research"
    EXECUTION = "execution"


class AgentStatus(str, Enum):
    IDLE = "idle"
    WORKING = "working"
    DONE = "done"
    ERROR = "error"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    agent: Optional[AgentRole] = None


class AgentTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_role: AgentRole
    instruction: str
    context: Optional[str] = None


class AgentResult(BaseModel):
    task_id: str
    agent_role: AgentRole
    agent_name: str
    output: str
    success: bool = True
    error: Optional[str] = None


class AgentStatusUpdate(BaseModel):
    agent_role: AgentRole
    agent_name: str
    status: AgentStatus
    message: Optional[str] = None


class UserRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class FinalResponse(BaseModel):
    session_id: str
    user_message: str
    final_answer: str
    agent_trace: list[AgentResult] = []
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class WebSocketMessage(BaseModel):
    type: str  # "status_update" | "final_response" | "error"
    payload: dict
