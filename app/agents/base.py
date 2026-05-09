from abc import ABC, abstractmethod

from app.schemas.context import AgentType, SharedContext
from app.schemas.tools import ToolResponse, ToolResultEvaluation


class AgentResult:
    def __init__(self, agent: AgentType, payload: object, context_delta: dict[str, object]) -> None:
        self.agent = agent
        self.payload = payload
        self.context_delta = context_delta


class Agent(ABC):
    agent_type: AgentType
    maximum_context_budget: int = 6000
    reserved_output_budget: int = 800

    @abstractmethod
    async def run(self, context: SharedContext) -> AgentResult:
        raise NotImplementedError

    def check_remaining_budget(self, context: SharedContext) -> int | None:
        for check in reversed(context.budget_checks):
            if check.agent_id == str(self.agent_type):
                return check.remaining_tokens
        return None

    def estimate_context_size(self, context: SharedContext) -> int | None:
        for check in reversed(context.budget_checks):
            if check.agent_id == str(self.agent_type):
                return check.current_tokens
        return None

    def request_context_expansion(self, requested_tokens: int, reason: str) -> dict[str, object]:
        return {
            "agent_id": str(self.agent_type),
            "requested_tokens": requested_tokens,
            "reason": reason,
            "requires_orchestrator_approval": True,
        }

    def trigger_compression(self, reason: str) -> dict[str, object]:
        return {
            "agent_id": str(self.agent_type),
            "reason": reason,
            "requires_orchestrator_approval": True,
        }

    def evaluate_tool_result(self, response: ToolResponse, context: SharedContext) -> ToolResultEvaluation:
        if response.ok:
            return ToolResultEvaluation(
                tool_name=response.tool_name,
                agent_id=str(self.agent_type),
                decision="accept",
                reason="Tool completed successfully and no agent-specific rejection rule applied.",
                confidence=0.6,
            )
        decision = "retry" if response.failure and response.failure.retryable else "reject"
        return ToolResultEvaluation(
            tool_name=response.tool_name,
            agent_id=str(self.agent_type),
            decision=decision,
            reason=response.failure.message if response.failure else "Tool did not return a usable response.",
            confidence=0.2,
        )
