from collections.abc import Callable
from uuid import uuid4

from app.core.context import SharedContextManager
from app.core.logging import get_logger
from app.observability.bus import global_event_bus
from app.observability.schemas import StreamPayload
from app.schemas.context import SharedContext
from app.schemas.tools import (
    RetryAttempt,
    ToolExecutionLog,
    ToolName,
    ToolRequest,
    ToolResponse,
    ToolResultEvaluation,
    ToolStatus,
)
from app.tools.base import Tool

logger = get_logger(__name__)

ToolEvaluator = Callable[[ToolResponse, SharedContext], ToolResultEvaluation]


class ToolRetryManager:
    def __init__(self, context_manager: SharedContextManager, max_retries: int = 2) -> None:
        self.context_manager = context_manager
        self.max_retries = max_retries

    async def execute(
        self,
        tool: Tool,
        request: ToolRequest,
        context: SharedContext,
        evaluator: ToolEvaluator,
    ) -> ToolResponse:
        current_request = request
        final_response: ToolResponse | None = None

        for retry_count in range(self.max_retries + 1):
            job_id = context.execution_metadata.get("job_id", context.context_id)
            await global_event_bus.publish(
                "tool_started",
                job_id,
                StreamPayload(
                    agent_id=request.agent_id,
                    tools_in_flight=[str(request.tool_name)],
                    data={"tool_name": request.tool_name, "retry_count": retry_count},
                ),
                agent_id=request.agent_id,
                input_value=current_request.input,
            )
            response = await tool.run(current_request)
            response.retry_count = retry_count
            final_response = response
            evaluation = evaluator(response, context)
            accepted_or_rejected = self._log_decision(evaluation)
            log = ToolExecutionLog(
                tool_name=response.tool_name,
                agent_id=response.agent_id,
                input=current_request.input,
                output=response.output,
                latency_ms=response.latency_ms,
                retry_count=retry_count,
                accepted_or_rejected=accepted_or_rejected,
                failure_type=response.status if not response.ok else None,
                error_code=response.failure.error_code if response.failure else None,
                request_id=response.request_id,
            )
            self.context_manager.record_tool_response(context, response)
            self.context_manager.record_tool_execution_log(context, log)
            self._structured_log(log, evaluation)
            await global_event_bus.publish(
                "tool_completed",
                job_id,
                StreamPayload(
                    agent_id=response.agent_id,
                    data={
                        "tool_name": response.tool_name,
                        "status": response.status,
                        "accepted_or_rejected": accepted_or_rejected,
                        "retry_count": retry_count,
                    },
                ),
                agent_id=response.agent_id,
                output_value=response.model_dump(mode="json"),
                latency_ms=response.latency_ms,
            )

            if evaluation.decision == "accept":
                return response
            if evaluation.decision == "reject" or retry_count >= self.max_retries:
                return response

            modified_input = self._modify_input(response.tool_name, current_request.input, response.status)
            attempt = RetryAttempt(
                attempt=retry_count + 1,
                tool_name=response.tool_name,
                agent_id=response.agent_id,
                original_input=current_request.input,
                modified_input=modified_input,
                failure_type=response.status,
                reason=evaluation.reason,
            )
            self.context_manager.record_retry_attempt(context, attempt)
            await global_event_bus.publish(
                "retry",
                job_id,
                StreamPayload(
                    agent_id=response.agent_id,
                    data=attempt.model_dump(mode="json"),
                ),
                agent_id=response.agent_id,
                input_value=current_request.input,
                output_value=modified_input,
            )
            logger.info(
                "tool_retry_scheduled",
                extra={
                    "event": "tool_retry_scheduled",
                    "context": {
                        "context_id": context.context_id,
                        "tool_name": response.tool_name,
                        "agent_id": response.agent_id,
                        "retry_count": retry_count + 1,
                        "failure_type": response.status,
                        "reason": evaluation.reason,
                    },
                },
            )
            current_request = current_request.model_copy(
                update={"request_id": str(uuid4()), "input": modified_input}
            )

        return final_response

    def _modify_input(self, tool_name: ToolName, original_input: dict[str, object], failure_type: ToolStatus) -> dict[str, object]:
        modified = dict(original_input)
        if tool_name == ToolName.WEB_SEARCH:
            query = str(modified.get("query", ""))
            keywords = [word for word in query.replace(",", " ").split() if len(word) > 3]
            modified["query"] = " ".join(keywords[:8]) or query[:80]
            modified["fallback"] = "simplified_search_query"
        elif tool_name == ToolName.DATABASE_LOOKUP:
            query = str(modified.get("query", ""))
            modified["query"] = "retrieval evaluation" if failure_type == ToolStatus.EMPTY_RESULTS else query[:120]
            modified["fallback"] = "narrowed_sql_scope"
        elif tool_name == ToolName.PYTHON_SANDBOX:
            code = str(modified.get("code", ""))
            modified["code"] = self._sanitize_code_for_retry(code)
            modified["fallback"] = "sanitized_python_snippet"
        elif tool_name == ToolName.SELF_REFLECTION:
            outputs = modified.get("previous_outputs", [])
            if isinstance(outputs, list):
                modified["previous_outputs"] = [str(item)[:500] for item in outputs if str(item).strip()]
            modified["fallback"] = "trimmed_reflection_input"
        return modified

    def _sanitize_code_for_retry(self, code: str) -> str:
        allowed_lines = []
        for line in code.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")) or any(token in stripped for token in ("open(", "eval(", "exec(")):
                continue
            allowed_lines.append(line)
        return "\n".join(allowed_lines) or "print('sandbox retry produced no executable code')"

    def _log_decision(self, evaluation: ToolResultEvaluation) -> str:
        if evaluation.decision == "accept":
            return "accepted"
        if evaluation.decision == "retry":
            return "retry_requested"
        return "rejected"

    def _structured_log(self, log: ToolExecutionLog, evaluation: ToolResultEvaluation) -> None:
        logger.info(
            "tool_execution",
            extra={
                "event": "tool_execution",
                "context": {
                    "tool_name": log.tool_name,
                    "agent_id": log.agent_id,
                    "input": log.input,
                    "output": log.output,
                    "latency_ms": log.latency_ms,
                    "retry_count": log.retry_count,
                    "accepted_or_rejected": log.accepted_or_rejected,
                    "timestamp": log.timestamp,
                    "failure_type": log.failure_type,
                    "error_code": log.error_code,
                    "evaluation_reason": evaluation.reason,
                },
            },
        )
