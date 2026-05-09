import pytest

from app.core.context import SharedContextManager
from app.evaluation.runner import EvaluationRunner
from app.observability.storage import ObservabilityStorage
from app.orchestrator.engine import Orchestrator
from app.prompts.registry import PromptRegistry
from app.schemas.context import AgentType


@pytest.mark.asyncio
async def test_orchestrator_produces_synthesis_with_provenance() -> None:
    orchestrator = Orchestrator(context_manager=SharedContextManager())
    context = await orchestrator.run(
        "Compare vector search and keyword search for a support chatbot, then recommend an evaluation plan.",
        max_steps=10,
    )

    assert context.synthesis_output is not None
    assert context.synthesis_output.provenance
    assert any(decision.selected_agent == AgentType.DECOMPOSITION for decision in context.routing_decisions)
    assert any(decision.selected_agent == AgentType.RETRIEVAL for decision in context.routing_decisions)
    assert any(decision.selected_agent == AgentType.CRITIQUE for decision in context.routing_decisions)
    assert any(decision.selected_agent == AgentType.SYNTHESIS for decision in context.routing_decisions)
    assert all(len(claim.source_chunk_ids) >= 2 for claim in context.claims)
    assert context.tool_execution_logs
    assert all(log.accepted_or_rejected in {"accepted", "rejected", "retry_requested"} for log in context.tool_execution_logs)


@pytest.mark.asyncio
async def test_tool_failures_are_structured_and_retryable() -> None:
    orchestrator = Orchestrator(context_manager=SharedContextManager())
    context = await orchestrator.run("zzzz qqqq obscure nonexistent lookup", max_steps=8)

    assert context.retry_attempts
    assert any(log.failure_type for log in context.tool_execution_logs)
    assert all(response.failure is not None for response in context.tool_responses if not response.ok)


@pytest.mark.asyncio
async def test_context_budget_compresses_conversational_filler() -> None:
    orchestrator = Orchestrator(context_manager=SharedContextManager())
    filler = ["We discussed repeated preferences and non-critical phrasing. " * 80 for _ in range(6)]
    context = await orchestrator.run(
        "Compare vector search and keyword search.",
        max_steps=8,
        conversational_history=filler,
    )

    assert context.compression_events
    assert context.compressed_context_summary
    assert context.conversational_history == []
    assert context.synthesis_output is not None
    assert any(violation.policy_action == "compression_triggered" for violation in context.overflow_violations)


def test_evaluation_suite_has_exactly_15_cases() -> None:
    cases = EvaluationRunner().load_cases()

    assert len(cases) == 15
    assert len([case for case in cases if case.category == "straightforward"]) == 5
    assert len([case for case in cases if case.category == "ambiguous"]) == 5
    assert len([case for case in cases if case.category == "adversarial"]) == 5


def test_prompt_registry_has_active_defaults() -> None:
    prompts = PromptRegistry().list_active()

    assert {prompt.agent_name for prompt in prompts} >= {"decomposition", "retrieval", "critique", "synthesis", "compression"}


@pytest.mark.asyncio
async def test_observability_trace_is_persisted() -> None:
    job_id = "pytest-observability-trace"
    orchestrator = Orchestrator(context_manager=SharedContextManager())
    await orchestrator.run("Compare vector search and keyword search.", max_steps=8, job_id=job_id)

    trace = ObservabilityStorage().execution_trace(job_id)

    assert trace.status == "completed"
    assert any(step.payload.get("stream_event_type") == "token" for step in trace.steps)
    assert any(step.payload.get("stream_event_type") == "tool_completed" for step in trace.steps)
