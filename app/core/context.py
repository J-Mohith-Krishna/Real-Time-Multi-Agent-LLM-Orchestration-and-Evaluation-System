from copy import deepcopy
from typing import Any
from uuid import uuid4

from app.core.time import utc_now
from app.schemas.context import (
    AgentRun,
    AgentType,
    ClaimAssessment,
    CritiqueOutput,
    ExecutionStatus,
    RetrievedChunk,
    RoutingDecision,
    SharedContext,
    Subtask,
    SynthesisOutput,
)
from app.schemas.budget import BudgetCheckResult, BudgetUsage, CompressionEvent, OverflowViolation
from app.schemas.tools import RetryAttempt, ToolExecutionLog, ToolResponse


class SharedContextManager:
    """Owns all shared-state mutation so agents remain isolated from each other."""

    def create(self, query: str) -> SharedContext:
        return SharedContext(
            context_id=str(uuid4()),
            query=query,
            execution_metadata={"created_at": utc_now(), "status": ExecutionStatus.RUNNING},
        )

    def snapshot(self, context: SharedContext) -> SharedContext:
        return deepcopy(context)

    def record_routing_decision(self, context: SharedContext, decision: RoutingDecision) -> None:
        context.routing_decisions.append(decision)
        context.updated_at = utc_now()

    def record_agent_run(self, context: SharedContext, run: AgentRun) -> None:
        context.agent_runs.append(run)
        context.updated_at = utc_now()

    def record_tool_response(self, context: SharedContext, response: ToolResponse) -> None:
        context.tool_responses.append(response)
        context.updated_at = utc_now()

    def record_tool_execution_log(self, context: SharedContext, log: ToolExecutionLog) -> None:
        context.tool_execution_logs.append(log)
        context.updated_at = utc_now()

    def record_retry_attempt(self, context: SharedContext, attempt: RetryAttempt) -> None:
        context.retry_attempts.append(attempt)
        context.updated_at = utc_now()

    def record_budget_check(self, context: SharedContext, check: BudgetCheckResult) -> None:
        context.budget_checks.append(check)
        context.updated_at = utc_now()

    def record_budget_usage(self, context: SharedContext, usage: BudgetUsage) -> None:
        context.budget_usages.append(usage)
        context.updated_at = utc_now()

    def record_compression_event(self, context: SharedContext, event: CompressionEvent) -> None:
        context.compression_events.append(event)
        context.updated_at = utc_now()

    def record_overflow_violation(self, context: SharedContext, violation: OverflowViolation) -> None:
        context.overflow_violations.append(violation)
        context.updated_at = utc_now()

    def set_compressed_summary(self, context: SharedContext, summary: str, remaining_history: list[str]) -> None:
        context.compressed_context_summary = summary
        context.conversational_history = remaining_history
        context.updated_at = utc_now()

    def add_subtasks(self, context: SharedContext, subtasks: list[Subtask]) -> None:
        existing = {task.id for task in context.subtasks}
        context.subtasks.extend(task for task in subtasks if task.id not in existing)
        context.updated_at = utc_now()

    def update_subtask_answer(self, context: SharedContext, task_id: str, answer: str, confidence: float) -> None:
        for task in context.subtasks:
            if task.id == task_id:
                task.answer = answer
                task.confidence = confidence
                task.status = "completed"
                context.updated_at = utc_now()
                return
        raise ValueError(f"Unknown subtask id: {task_id}")

    def add_retrieved_chunks(self, context: SharedContext, chunks: list[RetrievedChunk]) -> None:
        existing = {chunk.id for chunk in context.retrieved_chunks}
        context.retrieved_chunks.extend(chunk for chunk in chunks if chunk.id not in existing)
        context.updated_at = utc_now()

    def add_claims(self, context: SharedContext, claims: list[ClaimAssessment]) -> None:
        context.claims.extend(claims)
        context.updated_at = utc_now()

    def set_critique(self, context: SharedContext, critique: CritiqueOutput) -> None:
        context.critique_outputs.append(critique)
        context.updated_at = utc_now()

    def set_synthesis(self, context: SharedContext, synthesis: SynthesisOutput) -> None:
        context.synthesis_output = synthesis
        context.updated_at = utc_now()

    def set_failure(self, context: SharedContext, error: str) -> None:
        context.execution_metadata["status"] = ExecutionStatus.FAILED
        context.execution_metadata["error"] = error
        context.updated_at = utc_now()

    def set_completed(self, context: SharedContext) -> None:
        context.execution_metadata["status"] = ExecutionStatus.COMPLETED
        context.execution_metadata["completed_at"] = utc_now()
        context.updated_at = utc_now()

    def patch_metadata(self, context: SharedContext, values: dict[str, Any]) -> None:
        context.execution_metadata.update(values)
        context.updated_at = utc_now()
