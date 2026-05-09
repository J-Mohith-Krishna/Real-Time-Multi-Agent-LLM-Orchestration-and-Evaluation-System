import asyncio
import time
from collections import defaultdict
from uuid import uuid4

from app.agents.base import Agent, AgentResult
from app.agents.critique import CritiqueAgent
from app.agents.decomposition import DecompositionAgent
from app.agents.retrieval import RetrievalAgent
from app.agents.synthesis import SynthesisAgent
from app.core.context import SharedContextManager
from app.core.budget import ContextBudgetManager
from app.core.logging import get_logger
from app.core.time import utc_now
from app.schemas.budget import ContextBudget
from app.schemas.context import AgentRun, AgentType, RoutingDecision, SharedContext
from app.schemas.tools import ToolName, ToolRequest
from app.prompts.registry import PromptRegistry
from app.observability.bus import StreamEventBus, global_event_bus
from app.observability.schemas import StreamPayload
from app.tools.registry import build_tool_registry
from app.tools.retry import ToolRetryManager

logger = get_logger(__name__)


class Orchestrator:
    """Central controller for every agent handoff and context mutation."""

    def __init__(
        self,
        context_manager: SharedContextManager,
        agents: dict[AgentType, Agent] | None = None,
        max_retries: int = 1,
        event_bus: StreamEventBus | None = None,
    ) -> None:
        self.context_manager = context_manager
        self.agents = agents or {
            AgentType.DECOMPOSITION: DecompositionAgent(),
            AgentType.RETRIEVAL: RetrievalAgent(),
            AgentType.CRITIQUE: CritiqueAgent(),
            AgentType.SYNTHESIS: SynthesisAgent(),
        }
        self.max_retries = max_retries
        self.tools = build_tool_registry()
        self.tool_retry_manager = ToolRetryManager(context_manager=context_manager, max_retries=2)
        self.budget_manager = ContextBudgetManager(context_manager=context_manager)
        self.prompt_registry = PromptRegistry()
        self.event_bus = event_bus or global_event_bus

    async def run(
        self,
        query: str,
        max_steps: int = 12,
        conversational_history: list[str] | None = None,
        job_id: str | None = None,
    ) -> SharedContext:
        context = self.context_manager.create(query=query)
        job_id = job_id or str(uuid4())
        self.context_manager.patch_metadata(
            context,
            {"active_prompts": self.prompt_registry.active_prompt_map(), "job_id": job_id},
        )
        if conversational_history:
            context.conversational_history = conversational_history
        retries: dict[AgentType, int] = defaultdict(int)
        await self.event_bus.publish(
            "job_started",
            job_id,
            StreamPayload(data={"query": query, "max_steps": max_steps}),
            input_value={"query": query, "max_steps": max_steps},
        )

        logger.info(
            "orchestration_started",
            extra={"event": "orchestration_started", "context": {"context_id": context.context_id}},
        )

        try:
            for step in range(1, max_steps + 1):
                self._promote_unblocked_tasks(context)
                decision = self._decide_next_step(context, step, retries)
                self.context_manager.record_routing_decision(context, decision)
                self._log_routing(context, decision)
                await self.event_bus.publish(
                    "routing_decision",
                    job_id,
                    StreamPayload(
                        active_agent=str(decision.selected_agent),
                        data=decision.model_dump(mode="json"),
                    ),
                    agent_id=str(decision.selected_agent),
                    input_value=decision.observed_state,
                    output_value=decision.model_dump(mode="json"),
                )
                for skip_decision in self._decide_skips(context, step, decision.selected_agent):
                    self.context_manager.record_routing_decision(context, skip_decision)
                    self._log_routing(context, skip_decision)

                if decision.action == "stop":
                    self.context_manager.set_completed(context)
                    break

                if decision.action == "skip":
                    continue

                try:
                    await self._prepare_tools_for_agent(context, decision.selected_agent)
                    budget_check = await self._enforce_budget_for_agent(context, decision.selected_agent, step)
                    if not budget_check.allowed:
                        self.context_manager.set_failure(context, budget_check.violation.message if budget_check.violation else "Context budget exceeded")
                        await self.event_bus.publish(
                            "error",
                            job_id,
                            StreamPayload(
                                agent_id=str(decision.selected_agent),
                                policy_violation=budget_check.violation.message if budget_check.violation else "Context budget exceeded",
                            ),
                            agent_id=str(decision.selected_agent),
                            policy_violation=budget_check.violation.message if budget_check.violation else "Context budget exceeded",
                        )
                        break
                    await self._invoke_agent(context, decision.selected_agent, retries[decision.selected_agent])
                    if decision.action == "retry" and decision.selected_agent == AgentType.RETRIEVAL:
                        retry_count = int(context.execution_metadata.get("critique_retrieval_retries", 0)) + 1
                        self.context_manager.patch_metadata(context, {"critique_retrieval_retries": retry_count})
                    if decision.selected_agent == AgentType.CRITIQUE:
                        self.context_manager.patch_metadata(context, {"critique_retrieval_retries": 0})
                    retries[decision.selected_agent] = 0
                except Exception as exc:
                    retries[decision.selected_agent] += 1
                    logger.exception(
                        "agent_failed",
                        extra={
                            "event": "agent_failed",
                            "context": {
                                "context_id": context.context_id,
                                "agent": decision.selected_agent,
                                "retry_count": retries[decision.selected_agent],
                            },
                        },
                    )
                    if retries[decision.selected_agent] > self.max_retries:
                        self.context_manager.set_failure(context, str(exc))
                        break
                    await asyncio.sleep(0.05 * retries[decision.selected_agent])
            else:
                self.context_manager.patch_metadata(context, {"status": "failed", "error": "max_steps_exceeded"})
        except Exception as exc:
            self.context_manager.set_failure(context, str(exc))
            raise

        logger.info(
            "orchestration_finished",
            extra={
                "event": "orchestration_finished",
                "context": {
                    "context_id": context.context_id,
                    "status": context.execution_metadata.get("status"),
                    "agent_runs": len(context.agent_runs),
                },
            },
        )
        await self.event_bus.publish(
            "job_completed",
            job_id,
            StreamPayload(data={"status": context.execution_metadata.get("status"), "context_id": context.context_id}),
            output_value=context.execution_metadata,
        )
        return context

    def _decide_next_step(
        self,
        context: SharedContext,
        step: int,
        retries: dict[AgentType, int],
    ) -> RoutingDecision:
        state = self._state_summary(context)

        if not context.subtasks:
            return RoutingDecision(
                step=step,
                selected_agent=AgentType.DECOMPOSITION,
                action="invoke",
                reason="No subtasks exist, so the query needs typed decomposition and dependency planning.",
                observed_state=state,
            )

        ready_tasks = [task for task in context.subtasks if task.status == "ready"]
        completed_tasks = [task for task in context.subtasks if task.status == "completed"]
        claims_have_multi_hop = any(len(claim.source_chunk_ids) >= 2 for claim in context.claims)

        if ready_tasks and not claims_have_multi_hop:
            return RoutingDecision(
                step=step,
                selected_agent=AgentType.RETRIEVAL,
                action="invoke",
                reason="Ready subtasks need evidence, and no claim is backed by the required two retrieved chunks yet.",
                observed_state=state,
            )

        if ready_tasks and len(completed_tasks) < len(context.subtasks):
            return RoutingDecision(
                step=step,
                selected_agent=AgentType.RETRIEVAL,
                action="invoke",
                reason="At least one dependency-unblocked subtask still needs a supported answer.",
                observed_state=state,
            )

        latest_critique = context.critique_outputs[-1] if context.critique_outputs else None
        if context.claims and latest_critique is None:
            return RoutingDecision(
                step=step,
                selected_agent=AgentType.CRITIQUE,
                action="invoke",
                reason="Claims exist but have not been reviewed with span-level confidence and disagreement checks.",
                observed_state=state,
            )

        critique_retrieval_retries = int(context.execution_metadata.get("critique_retrieval_retries", 0))
        if latest_critique and latest_critique.disagreements and critique_retrieval_retries < 2:
            unsupported = any("not backed" in item.reason or "not present" in item.reason for item in latest_critique.disagreements)
            if unsupported:
                return RoutingDecision(
                    step=step,
                    selected_agent=AgentType.RETRIEVAL,
                    action="retry",
                    reason="Critique found unsupported spans; retry retrieval before synthesis.",
                    observed_state=state,
                )

        if context.claims and context.synthesis_output is None:
            return RoutingDecision(
                step=step,
                selected_agent=AgentType.SYNTHESIS,
                action="invoke",
                reason="Reviewed claims are available and synthesis has not produced a final answer with provenance.",
                observed_state=state,
            )

        return RoutingDecision(
            step=step,
            selected_agent=AgentType.ORCHESTRATOR,
            action="stop",
            reason="All required context artifacts are present or no useful routing action remains.",
            observed_state=state,
        )

    async def _invoke_agent(self, context: SharedContext, agent_type: AgentType, retry_count: int) -> None:
        agent = self.agents[agent_type]
        started = utc_now()
        timer = time.perf_counter()

        logger.info(
            "agent_execution_started",
            extra={"event": "agent_execution_started", "context": {"context_id": context.context_id, "agent": agent_type}},
        )
        job_id = context.execution_metadata.get("job_id", context.context_id)
        await self.event_bus.publish(
            "agent_started",
            job_id,
            StreamPayload(agent_id=str(agent_type), active_agent=str(agent_type)),
            agent_id=str(agent_type),
        )

        result = await agent.run(self.context_manager.snapshot(context))
        if result.agent == AgentType.SYNTHESIS and getattr(result.payload, "final_answer", None):
            for token in result.payload.final_answer.split():
                await self.event_bus.publish(
                    "token",
                    job_id,
                    StreamPayload(agent_id=str(agent_type), token=token),
                    agent_id=str(agent_type),
                    token_count=1,
                )
        self._apply_agent_result(context, result)

        ended = utc_now()
        latency_ms = (time.perf_counter() - timer) * 1000
        run = AgentRun(
            agent=agent_type,
            started_at=started,
            ended_at=ended,
            latency_ms=round(latency_ms, 2),
            status="success",
            retry_count=retry_count,
            context_delta=result.context_delta,
        )
        self.context_manager.record_agent_run(context, run)
        await self.event_bus.publish(
            "agent_completed",
            job_id,
            StreamPayload(agent_id=str(agent_type), data={"latency_ms": run.latency_ms, "context_delta": result.context_delta}),
            agent_id=str(agent_type),
            output_value=result.context_delta,
            latency_ms=run.latency_ms,
        )
        if agent_type == AgentType.CRITIQUE:
            await self.event_bus.publish("critique_completed", job_id, StreamPayload(agent_id=str(agent_type)), agent_id=str(agent_type))
        if agent_type == AgentType.SYNTHESIS:
            await self.event_bus.publish("synthesis_completed", job_id, StreamPayload(agent_id=str(agent_type)), agent_id=str(agent_type))
        logger.info(
            "agent_execution_finished",
            extra={
                "event": "agent_execution_finished",
                "context": {
                    "context_id": context.context_id,
                    "agent": agent_type,
                    "latency_ms": run.latency_ms,
                    "context_delta": result.context_delta,
                },
            },
        )

    async def _enforce_budget_for_agent(self, context: SharedContext, agent_type: AgentType, turn: int):
        if agent_type not in self.agents:
            return self.budget_manager.check_remaining_budget(
                context,
                ContextBudget(
                    agent_id=str(agent_type),
                    maximum_context_budget=10000,
                    reserved_output_tokens=0,
                    effective_input_budget=10000,
                ),
            )

        agent = self.agents[agent_type]
        budget = ContextBudget(
            agent_id=str(agent_type),
            maximum_context_budget=agent.maximum_context_budget,
            reserved_output_tokens=agent.reserved_output_budget,
            effective_input_budget=max(agent.maximum_context_budget - agent.reserved_output_budget, 1),
        )
        return await self.budget_manager.enforce_budget(context, budget, turn)

    async def _prepare_tools_for_agent(self, context: SharedContext, agent_type: AgentType) -> None:
        if agent_type not in self.agents:
            return

        requests = self._tool_requests_for_agent(context, agent_type)
        if not requests:
            return

        agent = self.agents[agent_type]
        for request in requests:
            tool = self.tools[request.tool_name]
            await self.tool_retry_manager.execute(
                tool=tool,
                request=request,
                context=context,
                evaluator=lambda response, snapshot, current_agent=agent: current_agent.evaluate_tool_result(response, snapshot),
            )

    def _tool_requests_for_agent(self, context: SharedContext, agent_type: AgentType) -> list[ToolRequest]:
        if agent_type == AgentType.RETRIEVAL:
            ready_tasks = [task.description for task in context.subtasks if task.status == "ready"]
            query = " ".join([context.query, *ready_tasks]).strip()
            return [
                self._tool_request(ToolName.WEB_SEARCH, agent_type, {"query": query}, timeout_ms=1500),
                self._tool_request(ToolName.DATABASE_LOOKUP, agent_type, {"query": query}, timeout_ms=1500),
            ]

        if agent_type == AgentType.CRITIQUE:
            previous_outputs = [claim.text for claim in context.claims]
            return [
                self._tool_request(
                    ToolName.SELF_REFLECTION,
                    agent_type,
                    {"previous_outputs": previous_outputs},
                    timeout_ms=1000,
                )
            ]

        if agent_type == AgentType.SYNTHESIS:
            confidences = [claim.confidence for claim in context.claims]
            code = f"values = {confidences!r}\nprint(round(sum(values) / len(values), 3) if values else 0)"
            return [
                self._tool_request(
                    ToolName.PYTHON_SANDBOX,
                    agent_type,
                    {"code": code},
                    timeout_ms=1500,
                )
            ]

        return []

    def _tool_request(
        self,
        tool_name: ToolName,
        agent_type: AgentType,
        input_payload: dict[str, object],
        timeout_ms: int,
    ) -> ToolRequest:
        from uuid import uuid4

        return ToolRequest(
            request_id=str(uuid4()),
            tool_name=tool_name,
            agent_id=str(agent_type),
            input=input_payload,
            timeout_ms=timeout_ms,
        )

    def _apply_agent_result(self, context: SharedContext, result: AgentResult) -> None:
        if result.agent == AgentType.DECOMPOSITION:
            self.context_manager.add_subtasks(context, result.payload)
            return

        if result.agent == AgentType.RETRIEVAL:
            payload = result.payload
            self.context_manager.add_retrieved_chunks(context, payload["chunks"])
            self.context_manager.add_claims(context, payload["claims"])
            for claim in payload["claims"]:
                task_id = claim.id.removeprefix("claim-")
                self.context_manager.update_subtask_answer(context, task_id, claim.text, claim.confidence)
            return

        if result.agent == AgentType.CRITIQUE:
            self.context_manager.set_critique(context, result.payload)
            return

        if result.agent == AgentType.SYNTHESIS:
            self.context_manager.set_synthesis(context, result.payload)
            return

        raise ValueError(f"Unhandled agent result from {result.agent}")

    def _promote_unblocked_tasks(self, context: SharedContext) -> None:
        completed_ids = {task.id for task in context.subtasks if task.status == "completed"}
        for task in context.subtasks:
            if task.status == "blocked" and all(dependency in completed_ids for dependency in task.depends_on):
                task.status = "ready"

    def _state_summary(self, context: SharedContext) -> dict[str, object]:
        return {
            "subtasks": len(context.subtasks),
            "ready_subtasks": len([task for task in context.subtasks if task.status == "ready"]),
            "completed_subtasks": len([task for task in context.subtasks if task.status == "completed"]),
            "retrieved_chunks": len(context.retrieved_chunks),
            "claims": len(context.claims),
            "critique_runs": len(context.critique_outputs),
            "has_synthesis": context.synthesis_output is not None,
            "tool_responses": len(context.tool_responses),
            "tool_logs": len(context.tool_execution_logs),
            "tool_retries": len(context.retry_attempts),
            "budget_checks": len(context.budget_checks),
            "compression_events": len(context.compression_events),
            "overflow_violations": len(context.overflow_violations),
        }

    def _decide_skips(
        self,
        context: SharedContext,
        step: int,
        selected_agent: AgentType,
    ) -> list[RoutingDecision]:
        decisions: list[RoutingDecision] = []
        state = self._state_summary(context)
        completed_or_ready = all(task.status in {"ready", "completed"} for task in context.subtasks)

        if selected_agent != AgentType.DECOMPOSITION and context.subtasks:
            decisions.append(
                RoutingDecision(
                    step=step,
                    selected_agent=AgentType.DECOMPOSITION,
                    action="skip",
                    reason="Subtask graph already exists, so decomposition would duplicate planning work.",
                    observed_state=state,
                )
            )

        if selected_agent != AgentType.RETRIEVAL and context.claims and not any(task.status == "ready" for task in context.subtasks):
            decisions.append(
                RoutingDecision(
                    step=step,
                    selected_agent=AgentType.RETRIEVAL,
                    action="skip",
                    reason="No ready unresolved subtasks require additional retrieval at this point.",
                    observed_state=state,
                )
            )

        if selected_agent != AgentType.CRITIQUE and context.critique_outputs and completed_or_ready:
            decisions.append(
                RoutingDecision(
                    step=step,
                    selected_agent=AgentType.CRITIQUE,
                    action="skip",
                    reason="Latest claims have already been critiqued, so another critique pass is unnecessary.",
                    observed_state=state,
                )
            )

        return decisions

    def _log_routing(self, context: SharedContext, decision: RoutingDecision) -> None:
        logger.info(
            "routing_decision",
            extra={
                "event": "routing_decision",
                "context": {
                    "context_id": context.context_id,
                    "step": decision.step,
                    "agent": decision.selected_agent,
                    "action": decision.action,
                    "reason": decision.reason,
                    "observed_state": decision.observed_state,
                },
            },
        )
