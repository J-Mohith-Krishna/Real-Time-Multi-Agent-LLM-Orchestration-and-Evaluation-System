from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.time import utc_now


EvalCategory = Literal["straightforward", "ambiguous", "adversarial"]
EvalDimension = Literal[
    "answer_correctness",
    "citation_accuracy",
    "contradiction_resolution_quality",
    "tool_selection_efficiency",
    "context_budget_compliance",
    "critique_agreement_rate",
]


class EvalTestCase(BaseModel):
    id: str
    category: EvalCategory
    query: str
    expected_behavior: str
    reference_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class EvalDimensionScore(BaseModel):
    dimension: EvalDimension
    score: float = Field(ge=0.0, le=1.0)
    justification: str


class EvalCaseResult(BaseModel):
    test_case: EvalTestCase
    request: dict[str, Any]
    context_id: str
    final_answer: str | None
    scores: list[EvalDimensionScore]
    average_score: float = Field(ge=0.0, le=1.0)
    execution_trace: list[dict[str, Any]]
    routing_decisions: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    budget_checks: list[dict[str, Any]]
    output_context: dict[str, Any]
    error: str | None = None


class CategorySummary(BaseModel):
    category: EvalCategory
    case_count: int
    average_score: float = Field(ge=0.0, le=1.0)
    dimension_averages: dict[str, float]


class EvalRunSummary(BaseModel):
    evaluation_run_id: str
    timestamp: datetime
    system_version: str
    case_count: int
    overall_average: float = Field(ge=0.0, le=1.0)
    category_summaries: list[CategorySummary]
    dimension_averages: dict[str, float]


class EvalRunRecord(BaseModel):
    evaluation_run_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    system_version: str
    test_cases: list[EvalTestCase]
    case_results: list[EvalCaseResult]
    summary: EvalRunSummary
    agent_prompts: dict[str, str] = Field(default_factory=dict)
    aggregate_logs: list[dict[str, Any]] = Field(default_factory=list)


class RegressionDelta(BaseModel):
    test_case_id: str
    dimension: str
    before_score: float
    after_score: float
    delta: float
    regression: bool
    justification: str

