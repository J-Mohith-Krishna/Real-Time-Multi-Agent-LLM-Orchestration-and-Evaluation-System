from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.time import utc_now


StreamEventType = Literal[
    "job_started",
    "routing_decision",
    "agent_started",
    "agent_completed",
    "token",
    "tool_started",
    "tool_completed",
    "retry",
    "compression_triggered",
    "budget_update",
    "critique_completed",
    "synthesis_completed",
    "job_completed",
    "error",
]

LogEventType = Literal[
    "orchestration",
    "routing",
    "tool_call",
    "retry",
    "compression",
    "agent_output",
    "evaluation",
    "prompt_optimization",
    "approval_decision",
]


class StreamPayload(BaseModel):
    agent_id: str | None = None
    token: str | None = None
    active_agent: str | None = None
    tools_in_flight: list[str] = Field(default_factory=list)
    remaining_context_budget: int | None = None
    policy_violation: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class StreamEvent(BaseModel):
    event_type: StreamEventType
    job_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    payload: StreamPayload = Field(default_factory=StreamPayload)
    sequence: int = 0


class ObservabilityLog(BaseModel):
    timestamp: datetime = Field(default_factory=utc_now)
    job_id: str
    agent_id: str | None = None
    event_type: LogEventType
    input_hash: str | None = None
    output_hash: str | None = None
    latency_ms: float | None = None
    token_count: int | None = None
    context_tokens: int | None = None
    policy_violation: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    sequence: int = 0


class ActiveTool(BaseModel):
    tool_name: str
    agent_id: str
    started_at: datetime = Field(default_factory=utc_now)


class BudgetSnapshot(BaseModel):
    agent_id: str
    current_tokens: int
    remaining_tokens: int
    projected_tokens: int
    maximum_context_budget: int
    reserved_output_tokens: int


class JobStatus(BaseModel):
    job_id: str
    status: Literal["running", "completed", "failed"]
    active_agent: str | None = None
    tools_in_flight: list[ActiveTool] = Field(default_factory=list)
    latest_budget: BudgetSnapshot | None = None
    started_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TraceStep(BaseModel):
    sequence: int
    timestamp: datetime
    event_type: str
    agent_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ExecutionTrace(BaseModel):
    job_id: str
    status: str
    steps: list[TraceStep]

