import asyncio
import time
from abc import ABC, abstractmethod

from app.schemas.tools import ToolName, ToolRequest, ToolResponse, ToolStatus
from app.tools.failures import ToolFailureError, tool_failure


class Tool(ABC):
    tool_name: ToolName

    async def run(self, request: ToolRequest) -> ToolResponse:
        started = time.perf_counter()
        try:
            output = await asyncio.wait_for(self._execute(request), timeout=request.timeout_ms / 1000)
            latency_ms = (time.perf_counter() - started) * 1000
            return ToolResponse(
                request_id=request.request_id,
                tool_name=request.tool_name,
                agent_id=request.agent_id,
                status=ToolStatus.SUCCESS,
                output=output,
                latency_ms=round(latency_ms, 2),
            )
        except asyncio.TimeoutError:
            latency_ms = (time.perf_counter() - started) * 1000
            return ToolResponse(
                request_id=request.request_id,
                tool_name=request.tool_name,
                agent_id=request.agent_id,
                status=ToolStatus.TIMEOUT,
                failure=tool_failure(ToolStatus.TIMEOUT, "TOOL_TIMEOUT", f"{request.tool_name} exceeded timeout", True),
                latency_ms=round(latency_ms, 2),
            )
        except ToolFailureError as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            return ToolResponse(
                request_id=request.request_id,
                tool_name=request.tool_name,
                agent_id=request.agent_id,
                status=exc.failure.status,
                failure=exc.failure,
                latency_ms=round(latency_ms, 2),
            )
        except ValueError as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            status = ToolStatus.INVALID_SQL if "sql" in str(exc).lower() else ToolStatus.MALFORMED_INPUT
            code = "INVALID_SQL" if status == ToolStatus.INVALID_SQL else "MALFORMED_TOOL_INPUT"
            return ToolResponse(
                request_id=request.request_id,
                tool_name=request.tool_name,
                agent_id=request.agent_id,
                status=status,
                failure=tool_failure(status, code, str(exc), True),
                latency_ms=round(latency_ms, 2),
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            return ToolResponse(
                request_id=request.request_id,
                tool_name=request.tool_name,
                agent_id=request.agent_id,
                status=ToolStatus.RUNTIME_EXCEPTION,
                failure=tool_failure(ToolStatus.RUNTIME_EXCEPTION, "TOOL_RUNTIME_EXCEPTION", str(exc), False),
                latency_ms=round(latency_ms, 2),
            )

    @abstractmethod
    async def _execute(self, request: ToolRequest) -> dict[str, object]:
        raise NotImplementedError
