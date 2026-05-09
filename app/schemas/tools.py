from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.time import utc_now


class ToolName(StrEnum):
    WEB_SEARCH = "web_search"
    PYTHON_SANDBOX = "python_sandbox"
    DATABASE_LOOKUP = "database_lookup"
    SELF_REFLECTION = "self_reflection"


class ToolStatus(StrEnum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    MALFORMED_INPUT = "malformed_input"
    EMPTY_RESULTS = "empty_results"
    EXECUTION_ERROR = "execution_error"
    INVALID_SQL = "invalid_sql"
    RUNTIME_EXCEPTION = "runtime_exception"


class ToolFailure(BaseModel):
    status: ToolStatus
    error_code: str
    message: str
    retryable: bool
    details: dict[str, Any] = Field(default_factory=dict)


class ToolRequest(BaseModel):
    request_id: str
    tool_name: ToolName
    agent_id: str
    input: dict[str, Any]
    timeout_ms: int = Field(default=2000, ge=100, le=10000)
    created_at: datetime = Field(default_factory=utc_now)


class ToolResponse(BaseModel):
    request_id: str
    tool_name: ToolName
    agent_id: str
    status: ToolStatus
    output: dict[str, Any] | None = None
    failure: ToolFailure | None = None
    latency_ms: float
    retry_count: int = 0
    created_at: datetime = Field(default_factory=utc_now)

    @property
    def ok(self) -> bool:
        return self.status == ToolStatus.SUCCESS and self.failure is None


class RetryAttempt(BaseModel):
    attempt: int
    tool_name: ToolName
    agent_id: str
    original_input: dict[str, Any]
    modified_input: dict[str, Any]
    failure_type: ToolStatus
    reason: str
    created_at: datetime = Field(default_factory=utc_now)


class ToolResultEvaluation(BaseModel):
    tool_name: ToolName
    agent_id: str
    decision: Literal["accept", "reject", "retry"]
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)


class ToolExecutionLog(BaseModel):
    tool_name: ToolName
    agent_id: str
    input: dict[str, Any]
    output: dict[str, Any] | None = None
    latency_ms: float
    retry_count: int
    accepted_or_rejected: Literal["accepted", "rejected", "retry_requested"]
    timestamp: datetime = Field(default_factory=utc_now)
    failure_type: ToolStatus | None = None
    error_code: str | None = None
    request_id: str


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class SearchToolOutput(BaseModel):
    query: str
    results: list[SearchResult]


class SandboxResult(BaseModel):
    stdout: str
    stderr: str
    exit_code: int
    execution_time_ms: float


class DatabaseQueryResult(BaseModel):
    generated_sql: str
    rows: list[dict[str, Any]]
    row_count: int


class ContradictionReport(BaseModel):
    left_span: str
    right_span: str
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)


class ReflectionResult(BaseModel):
    inspected_items: int
    contradictions: list[ContradictionReport] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0.0, le=1.0)
