import time
from copy import deepcopy

from app.agents.compression import CompressionAgent
from app.core.context import SharedContextManager
from app.core.logging import get_logger
from app.core.tokens import estimate_mixed_tokens, estimate_object_tokens
from app.observability.bus import global_event_bus
from app.observability.schemas import StreamPayload
from app.schemas.budget import (
    BudgetCheckResult,
    BudgetUsage,
    CompressionEvent,
    CompressionPolicy,
    ContextBudget,
    OverflowViolation,
)
from app.schemas.context import AgentType, SharedContext

logger = get_logger(__name__)


class ContextBudgetManager:
    def __init__(
        self,
        context_manager: SharedContextManager,
        compression_agent: CompressionAgent | None = None,
        policy: CompressionPolicy | None = None,
    ) -> None:
        self.context_manager = context_manager
        self.compression_agent = compression_agent or CompressionAgent()
        self.policy = policy or CompressionPolicy()

    def estimate_context_size(self, context: SharedContext) -> int:
        structured = self._structured_projection(context)
        text_values = [context.compressed_context_summary or "", *context.conversational_history]
        return estimate_mixed_tokens(text_values, structured).total_tokens

    def check_remaining_budget(self, context: SharedContext, budget: ContextBudget) -> BudgetCheckResult:
        current_tokens = self.estimate_context_size(context)
        projected_tokens = current_tokens + budget.reserved_output_tokens
        remaining_tokens = budget.effective_input_budget - current_tokens
        violation = None
        requires_compression = projected_tokens > budget.maximum_context_budget

        if projected_tokens > budget.maximum_context_budget:
            violation = OverflowViolation(
                agent_id=budget.agent_id,
                attempted_tokens=projected_tokens,
                maximum_context_budget=budget.maximum_context_budget,
                reserved_output_tokens=budget.reserved_output_tokens,
                overflow_tokens=projected_tokens - budget.maximum_context_budget,
                policy_action="compression_triggered",
                message="Projected context would exceed the declared agent budget.",
            )

        return BudgetCheckResult(
            agent_id=budget.agent_id,
            allowed=projected_tokens <= budget.maximum_context_budget,
            current_tokens=current_tokens,
            remaining_tokens=remaining_tokens,
            projected_tokens=projected_tokens,
            maximum_context_budget=budget.maximum_context_budget,
            reserved_output_tokens=budget.reserved_output_tokens,
            requires_compression=requires_compression,
            violation=violation,
        )

    def request_context_expansion(self, context: SharedContext, agent_id: str, requested_tokens: int, reason: str) -> OverflowViolation:
        violation = OverflowViolation(
            agent_id=agent_id,
            attempted_tokens=requested_tokens,
            maximum_context_budget=requested_tokens,
            reserved_output_tokens=0,
            overflow_tokens=0,
            policy_action="expansion_requested",
            message=reason,
        )
        self.context_manager.record_overflow_violation(context, violation)
        return violation

    async def enforce_budget(self, context: SharedContext, budget: ContextBudget, turn: int) -> BudgetCheckResult:
        self._log_budget_declaration(context, budget)
        check = self.check_remaining_budget(context, budget)
        self.context_manager.record_budget_check(context, check)
        self._log_budget_check(context, check)
        await self._publish_budget(context, check)

        if check.allowed:
            self._record_usage(context, budget, turn, check, compressed_tokens=0)
            return check

        if check.violation:
            self.context_manager.record_overflow_violation(context, check.violation)
            self._log_overflow(context, check.violation)

        compression_event = await self.trigger_compression(context, str(budget.agent_id), "pre_agent_budget_enforcement")
        check_after = self.check_remaining_budget(context, budget)
        self.context_manager.record_budget_check(context, check_after)
        await self._publish_budget(context, check_after)
        self._record_usage(context, budget, turn, check_after, compressed_tokens=compression_event.compressed_tokens)

        if not check_after.allowed:
            violation = OverflowViolation(
                agent_id=budget.agent_id,
                attempted_tokens=check_after.projected_tokens,
                maximum_context_budget=budget.maximum_context_budget,
                reserved_output_tokens=budget.reserved_output_tokens,
                overflow_tokens=check_after.projected_tokens - budget.maximum_context_budget,
                policy_action="blocked",
                message="Context still exceeds budget after compression; structured data was preserved and execution is blocked.",
            )
            self.context_manager.record_overflow_violation(context, violation)
            self._log_overflow(context, violation)
            return check_after.model_copy(update={"allowed": False, "violation": violation})

        return check_after

    async def trigger_compression(self, context: SharedContext, agent_id: str, reason: str) -> CompressionEvent:
        started = time.perf_counter()
        result = self.compression_agent.compress(context, self.policy)
        remaining_history: list[str] = []
        if result.summary:
            summary = self._merge_summary(context.compressed_context_summary, result.summary)
            self.context_manager.set_compressed_summary(context, summary, remaining_history)

        latency_ms = (time.perf_counter() - started) * 1000
        ratio = result.compressed_tokens / result.before_tokens if result.before_tokens else 0.0
        event = CompressionEvent(
            agent_id=agent_id,
            reason=reason,
            before_tokens=result.before_tokens,
            after_tokens=result.after_tokens,
            compressed_tokens=result.compressed_tokens,
            compression_ratio=round(ratio, 3),
            preserved_structured_fields=result.preserved_structured_fields,
            lossy_fields=result.lossy_fields,
            latency_ms=round(latency_ms, 2),
        )
        self.context_manager.record_compression_event(context, event)
        self._log_compression(context, event)
        await global_event_bus.publish(
            "compression_triggered",
            context.execution_metadata.get("job_id", context.context_id),
            StreamPayload(agent_id=agent_id, data=event.model_dump(mode="json")),
            agent_id=agent_id,
            output_value=event.model_dump(mode="json"),
            latency_ms=event.latency_ms,
            context_tokens=event.after_tokens,
        )
        return event

    async def _publish_budget(self, context: SharedContext, check: BudgetCheckResult) -> None:
        await global_event_bus.publish(
            "budget_update",
            context.execution_metadata.get("job_id", context.context_id),
            StreamPayload(
                agent_id=check.agent_id,
                remaining_context_budget=check.remaining_tokens,
                policy_violation=check.violation.message if check.violation else None,
                data=check.model_dump(mode="json"),
            ),
            agent_id=check.agent_id,
            output_value=check.model_dump(mode="json"),
            context_tokens=check.current_tokens,
            policy_violation=check.violation.message if check.violation else None,
        )

    def _structured_projection(self, context: SharedContext) -> dict[str, object]:
        return {
            "query": context.query,
            "subtasks": context.subtasks,
            "retrieved_chunks": context.retrieved_chunks,
            "claims": context.claims,
            "critique_outputs": context.critique_outputs,
            "synthesis_output": context.synthesis_output,
            "routing_decisions": context.routing_decisions,
            "agent_runs": context.agent_runs,
            "tool_responses": context.tool_responses,
            "tool_execution_logs": context.tool_execution_logs,
            "retry_attempts": context.retry_attempts,
            "execution_metadata": context.execution_metadata,
        }

    def _record_usage(
        self,
        context: SharedContext,
        budget: ContextBudget,
        turn: int,
        check: BudgetCheckResult,
        compressed_tokens: int,
    ) -> None:
        tool_output_tokens = estimate_object_tokens(context.tool_responses).total_tokens
        run_total = sum(usage.current_tokens for usage in context.budget_usages) + check.current_tokens
        usage = BudgetUsage(
            agent_id=budget.agent_id,
            turn=turn,
            current_tokens=check.current_tokens,
            remaining_tokens=check.remaining_tokens,
            projected_tokens=check.projected_tokens,
            compressed_tokens=compressed_tokens,
            reserved_output_tokens=budget.reserved_output_tokens,
            tool_output_tokens=tool_output_tokens,
            run_total_tokens=run_total,
        )
        self.context_manager.record_budget_usage(context, usage)

    def _merge_summary(self, previous: str | None, new: str) -> str:
        if previous:
            return f"{previous}\n{new}"
        return new

    def _log_budget_declaration(self, context: SharedContext, budget: ContextBudget) -> None:
        logger.info(
            "agent_budget_declared",
            extra={
                "event": "agent_budget_declared",
                "context": {"context_id": context.context_id, **budget.model_dump()},
            },
        )

    def _log_budget_check(self, context: SharedContext, check: BudgetCheckResult) -> None:
        logger.info(
            "context_budget_check",
            extra={
                "event": "context_budget_check",
                "context": {"context_id": context.context_id, **check.model_dump()},
            },
        )

    def _log_compression(self, context: SharedContext, event: CompressionEvent) -> None:
        logger.info(
            "context_compression",
            extra={
                "event": "context_compression",
                "context": {"context_id": context.context_id, **event.model_dump()},
            },
        )

    def _log_overflow(self, context: SharedContext, violation: OverflowViolation) -> None:
        logger.warning(
            "context_overflow_violation",
            extra={
                "event": "context_overflow_violation",
                "context": {"context_id": context.context_id, **violation.model_dump()},
            },
        )
