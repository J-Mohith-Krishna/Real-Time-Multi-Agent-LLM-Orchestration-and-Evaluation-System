from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.time import utc_now
from app.schemas.budget import BudgetCheckResult, BudgetUsage, CompressionEvent, OverflowViolation
from app.schemas.tools import RetryAttempt, ToolExecutionLog, ToolResponse


class AgentType(StrEnum):
    ORCHESTRATOR = "orchestrator"
    DECOMPOSITION = "decomposition"
    RETRIEVAL = "retrieval"
    CRITIQUE = "critique"
    SYNTHESIS = "synthesis"
    COMPRESSION = "compression"


class ExecutionStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Subtask(BaseModel):
    id: str
    title: str
    task_type: Literal["fact_lookup", "comparison", "recommendation", "explanation", "evaluation"]
    description: str
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "ready", "running", "completed", "blocked"] = "pending"
    answer: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    id: str
    source: str
    title: str
    text: str
    score: float = Field(ge=0.0, le=1.0)
    related_subtask_ids: list[str] = Field(default_factory=list)


class ClaimAssessment(BaseModel):
    id: str
    text: str
    source_agent: AgentType
    source_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class SpanDisagreement(BaseModel):
    span_text: str
    source_agent: AgentType
    reason: str
    severity: Literal["low", "medium", "high"]
    suggested_resolution: str


class CritiqueOutput(BaseModel):
    reviewer: AgentType = AgentType.CRITIQUE
    claim_assessments: list[ClaimAssessment] = Field(default_factory=list)
    disagreements: list[SpanDisagreement] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ProvenanceItem(BaseModel):
    answer_section: str
    source_agent: AgentType
    source_chunk_id: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str


class SynthesisOutput(BaseModel):
    final_answer: str
    resolved_contradictions: list[str] = Field(default_factory=list)
    provenance: list[ProvenanceItem] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)


class RoutingDecision(BaseModel):
    step: int
    selected_agent: AgentType
    action: Literal["invoke", "skip", "retry", "stop"]
    reason: str
    observed_state: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class AgentRun(BaseModel):
    agent: AgentType
    started_at: datetime
    ended_at: datetime
    latency_ms: float
    status: Literal["success", "failure"]
    error: str | None = None
    retry_count: int = 0
    context_delta: dict[str, Any] = Field(default_factory=dict)


class SharedContext(BaseModel):
    context_id: str
    query: str
    subtasks: list[Subtask] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    claims: list[ClaimAssessment] = Field(default_factory=list)
    critique_outputs: list[CritiqueOutput] = Field(default_factory=list)
    synthesis_output: SynthesisOutput | None = None
    routing_decisions: list[RoutingDecision] = Field(default_factory=list)
    agent_runs: list[AgentRun] = Field(default_factory=list)
    tool_responses: list[ToolResponse] = Field(default_factory=list)
    tool_execution_logs: list[ToolExecutionLog] = Field(default_factory=list)
    retry_attempts: list[RetryAttempt] = Field(default_factory=list)
    conversational_history: list[str] = Field(default_factory=list)
    compressed_context_summary: str | None = None
    budget_usages: list[BudgetUsage] = Field(default_factory=list)
    budget_checks: list[BudgetCheckResult] = Field(default_factory=list)
    compression_events: list[CompressionEvent] = Field(default_factory=list)
    overflow_violations: list[OverflowViolation] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
