from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.core.time import utc_now


class TokenEstimate(BaseModel):
    text_tokens: int
    structured_tokens: int
    total_tokens: int
    estimator: str = "heuristic_chars_per_token"


class ContextBudget(BaseModel):
    agent_id: str
    maximum_context_budget: int = Field(gt=0)
    reserved_output_tokens: int = Field(ge=0)
    effective_input_budget: int = Field(gt=0)


class BudgetUsage(BaseModel):
    agent_id: str
    turn: int
    current_tokens: int
    remaining_tokens: int
    projected_tokens: int
    compressed_tokens: int
    reserved_output_tokens: int
    tool_output_tokens: int
    run_total_tokens: int
    created_at: datetime = Field(default_factory=utc_now)


class CompressionPolicy(BaseModel):
    preserve_structured_fields: list[str] = Field(
        default_factory=lambda: [
            "tool_responses",
            "tool_execution_logs",
            "routing_decisions",
            "agent_runs",
            "retrieved_chunks",
            "claims",
            "critique_outputs",
            "synthesis_output",
            "retry_attempts",
            "provenance",
            "execution_metadata",
        ]
    )
    lossy_allowed_fields: list[str] = Field(default_factory=lambda: ["conversational_history"])
    target_reduction_ratio: float = Field(default=0.35, ge=0.05, le=0.9)
    max_summary_tokens: int = Field(default=240, ge=20)


class CompressionResult(BaseModel):
    before_tokens: int
    after_tokens: int
    compressed_tokens: int
    summary: str
    preserved_structured_fields: list[str]
    lossy_fields: list[str]


class CompressionEvent(BaseModel):
    agent_id: str
    reason: str
    before_tokens: int
    after_tokens: int
    compressed_tokens: int
    compression_ratio: float
    preserved_structured_fields: list[str]
    lossy_fields: list[str]
    latency_ms: float
    created_at: datetime = Field(default_factory=utc_now)


class OverflowViolation(BaseModel):
    agent_id: str
    attempted_tokens: int
    maximum_context_budget: int
    reserved_output_tokens: int
    overflow_tokens: int
    policy_action: Literal["compression_triggered", "blocked", "expansion_requested"]
    message: str
    created_at: datetime = Field(default_factory=utc_now)


class BudgetCheckResult(BaseModel):
    agent_id: str
    allowed: bool
    current_tokens: int
    remaining_tokens: int
    projected_tokens: int
    maximum_context_budget: int
    reserved_output_tokens: int
    requires_compression: bool
    violation: OverflowViolation | None = None
    created_at: datetime = Field(default_factory=utc_now)

