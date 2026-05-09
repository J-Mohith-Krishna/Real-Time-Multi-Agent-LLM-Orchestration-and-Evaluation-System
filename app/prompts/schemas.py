from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.time import utc_now


ProposalStatus = Literal["pending", "approved", "rejected", "applied"]


class PromptRecord(BaseModel):
    prompt_id: str
    agent_name: str
    version: int
    current_text: str
    created_at: datetime = Field(default_factory=utc_now)
    is_active: bool = True


class PromptDiff(BaseModel):
    diff_format: Literal["unified"] = "unified"
    diff_text: str
    changed_lines: int


class PromptProposal(BaseModel):
    proposal_id: str
    evaluation_run_id: str
    prompt_id: str
    original_prompt: str
    proposed_prompt: str
    structured_diff: PromptDiff
    justification: str
    target_dimensions: list[str]
    affected_case_ids: list[str]
    status: ProposalStatus = "pending"
    created_at: datetime = Field(default_factory=utc_now)
    reviewed_at: datetime | None = None
    reviewer: str | None = None
    reviewer_notes: str | None = None


class ProposalDecision(BaseModel):
    proposal_id: str
    decision: Literal["approve", "reject"]
    reviewer: str | None = None
    notes: str | None = None


class DimensionDelta(BaseModel):
    before: float
    after: float
    delta: float


class PerformanceDelta(BaseModel):
    overall: DimensionDelta
    metrics: dict[str, DimensionDelta]
    categories: dict[str, DimensionDelta]
    regression_count: int
    improvement_count: int


class ReEvaluationResult(BaseModel):
    re_evaluation_id: str
    proposal_id: str
    before_evaluation_run_id: str
    after_evaluation_run_id: str
    case_ids: list[str]
    performance_delta: PerformanceDelta
    created_at: datetime = Field(default_factory=utc_now)


class PromptOptimizationSummary(BaseModel):
    evaluation_run_id: str
    proposal_id: str | None
    selected_prompt_id: str | None
    selected_agent_name: str | None
    worst_dimension: str | None
    affected_case_ids: list[str] = Field(default_factory=list)
    justification: str
    created_at: datetime = Field(default_factory=utc_now)

