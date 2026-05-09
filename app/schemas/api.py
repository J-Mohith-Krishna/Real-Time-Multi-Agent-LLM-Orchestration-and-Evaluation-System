from pydantic import BaseModel, Field

from app.schemas.context import AgentRun, RoutingDecision, SharedContext, SynthesisOutput
from app.prompts.schemas import ProposalDecision


class OrchestrationRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    max_steps: int = Field(default=12, ge=3, le=30)
    conversational_history: list[str] = Field(default_factory=list)


class OrchestrationResponse(BaseModel):
    context_id: str
    final_answer: str | None
    synthesis: SynthesisOutput | None
    routing_decisions: list[RoutingDecision]
    execution_trace: list[AgentRun]
    context: SharedContext

    @classmethod
    def from_context(cls, context: SharedContext) -> "OrchestrationResponse":
        return cls(
            context_id=context.context_id,
            final_answer=context.synthesis_output.final_answer if context.synthesis_output else None,
            synthesis=context.synthesis_output,
            routing_decisions=context.routing_decisions,
            execution_trace=context.agent_runs,
            context=context,
        )


class PromptOptimizationRequest(BaseModel):
    evaluation_run_id: str
    failure_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class ProposalDecisionRequest(ProposalDecision):
    pass


class StreamingQueryRequest(OrchestrationRequest):
    job_id: str | None = None
