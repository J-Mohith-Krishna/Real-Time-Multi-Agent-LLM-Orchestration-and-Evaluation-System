import asyncio
from uuid import uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.context import SharedContextManager
from app.observability.bus import global_event_bus, sse_format
from app.observability.storage import ObservabilityStorage
from app.orchestrator.engine import Orchestrator
from app.prompts.approval import PromptApprovalWorkflow
from app.prompts.optimizer import PromptOptimizationAgent
from app.prompts.proposals import PromptProposalStore
from app.prompts.registry import PromptRegistry
from app.schemas.api import (
    OrchestrationRequest,
    OrchestrationResponse,
    PromptOptimizationRequest,
    ProposalDecisionRequest,
    StreamingQueryRequest,
)
from app.evaluation.storage import EvaluationStorage
from app.prompts.approval import PromptApprovalWorkflow
from app.prompts.schemas import PromptProposal
from app.core.time import utc_now

router = APIRouter(prefix="/v1", tags=["orchestration"])


def get_orchestrator() -> Orchestrator:
    return Orchestrator(context_manager=SharedContextManager())


@router.get("/health", include_in_schema=False)
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/orchestrate", response_model=OrchestrationResponse, include_in_schema=False)
async def orchestrate(
    request: OrchestrationRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> OrchestrationResponse:
    context = await orchestrator.run(
        query=request.query,
        max_steps=request.max_steps,
        conversational_history=request.conversational_history,
    )
    return OrchestrationResponse.from_context(context)


@router.get("/prompts/active", include_in_schema=False)
async def list_active_prompts() -> dict[str, object]:
    prompts = PromptRegistry().list_active()
    return {"prompts": [prompt.model_dump(mode="json") for prompt in prompts]}


@router.post("/prompts/optimize", include_in_schema=False)
async def optimize_prompt(request: PromptOptimizationRequest) -> dict[str, object]:
    optimizer = PromptOptimizationAgent(failure_threshold=request.failure_threshold)
    summary, proposal = await optimizer.propose_for_run_async(request.evaluation_run_id)
    return {
        "summary": summary.model_dump(mode="json"),
        "proposal": proposal.model_dump(mode="json") if proposal else None,
    }


@router.get("/prompts/proposals", include_in_schema=False)
async def list_prompt_proposals(limit: int = 20) -> dict[str, object]:
    proposals = PromptProposalStore().list_proposals(limit=limit)
    return {"proposals": [proposal.model_dump(mode="json") for proposal in proposals]}


@router.post("/prompts/proposals/decision")
async def decide_prompt_proposal(request: ProposalDecisionRequest) -> dict[str, object]:
    return await PromptApprovalWorkflow().decide(request)


@router.post("/query/stream")
async def stream_query(request: StreamingQueryRequest) -> StreamingResponse:
    job_id = request.job_id or str(uuid4())

    async def event_generator():
        queue = global_event_bus.register(job_id)
        run_task = asyncio.create_task(
            get_orchestrator().run(
                query=request.query,
                max_steps=request.max_steps,
                conversational_history=request.conversational_history,
                job_id=job_id,
            )
        )
        try:
            while True:
                event = await queue.get()
                yield sse_format(event)
                if event.event_type in {"job_completed", "error"}:
                    break
            await run_task
        finally:
            global_event_bus.unregister(job_id, queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/trace/{job_id}")
async def execution_trace(job_id: str) -> dict[str, object]:
    return ObservabilityStorage().execution_trace(job_id).model_dump(mode="json")


@router.get("/logs/{job_id}", include_in_schema=False)
async def raw_logs(job_id: str) -> dict[str, object]:
    logs = ObservabilityStorage().query_logs(job_id=job_id)
    return {"job_id": job_id, "logs": [log.model_dump(mode="json") for log in logs]}

@router.get("/evals/latest")
async def latest_evaluation_summary() -> dict[str, object]:
    runs = EvaluationStorage().list_runs(limit=1)
    if not runs:
        return {
            "error_code": "NO_EVALUATIONS_FOUND",
            "message": "No evaluation runs have been stored yet.",
            "job_id": None,
        }
    return runs[0]

@router.post("/evals/rerun-failed")
async def rerun_failed_cases(evaluation_run_id: str, case_ids: list[str]) -> dict[str, object]:
    storage = EvaluationStorage()
    record = storage.load_run(evaluation_run_id)

    workflow = PromptApprovalWorkflow()

    # Reuse the same internal logic used after prompt approval
    performance_result = await workflow._targeted_re_evaluation(
        PromptProposal(
            proposal_id="manual-rerun",
            evaluation_run_id=evaluation_run_id,
            prompt_id="manual",
            original_prompt="manual",
            proposed_prompt="manual",
            structured_diff="manual",
            justification="Manual rerun of failed cases",
            target_dimensions=[],
            affected_case_ids=case_ids,
            status="applied",
            created_at=utc_now(),
        )
    )

    return performance_result.model_dump(mode="json")