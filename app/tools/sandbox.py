import ast
import asyncio
import sys
import time

from app.schemas.tools import SandboxResult, ToolName, ToolRequest, ToolStatus
from app.tools.base import Tool
from app.tools.failures import ToolFailureError, tool_failure


DISALLOWED_IMPORTS = {"os", "sys", "subprocess", "socket", "pathlib", "shutil", "ctypes", "multiprocessing"}
DISALLOWED_CALLS = {"eval", "exec", "open", "compile", "__import__", "input"}


class PythonSandboxTool(Tool):
    tool_name = ToolName.PYTHON_SANDBOX

    async def _execute(self, request: ToolRequest) -> dict[str, object]:
        code = str(request.input.get("code", "")).strip()
        if not code:
            raise ValueError("Python sandbox requires a non-empty code snippet.")

        sanitized = self._sanitize(code)
        started = time.perf_counter()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            sanitized,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=max((request.timeout_ms - 100) / 1000, 0.1),
            )
        except asyncio.TimeoutError as exc:
            process.kill()
            await process.communicate()
            raise ToolFailureError(
                tool_failure(
                    ToolStatus.TIMEOUT,
                    "SANDBOX_TIMEOUT",
                    "Sandboxed Python execution exceeded timeout.",
                    True,
                )
            ) from exc
        execution_time_ms = (time.perf_counter() - started) * 1000
        result = SandboxResult(
            stdout=stdout.decode(errors="replace")[:4000],
            stderr=stderr.decode(errors="replace")[:4000],
            exit_code=process.returncode or 0,
            execution_time_ms=round(execution_time_ms, 2),
        )
        if result.exit_code != 0:
            raise ToolFailureError(
                tool_failure(
                    ToolStatus.EXECUTION_ERROR,
                    "SANDBOX_EXECUTION_ERROR",
                    "Sandboxed Python execution returned a non-zero exit code.",
                    True,
                    stderr=result.stderr,
                    exit_code=result.exit_code,
                )
            )
        return result.model_dump()

    def _sanitize(self, code: str) -> str:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            raise ValueError(f"Malformed Python input: {exc.msg}") from exc

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name.split(".")[0] for alias in node.names]
                if any(name in DISALLOWED_IMPORTS for name in names):
                    raise ValueError(f"Disallowed import in sandbox input: {', '.join(names)}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DISALLOWED_CALLS:
                raise ValueError(f"Disallowed call in sandbox input: {node.func.id}")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise ValueError("Dunder attribute access is not allowed in sandbox input.")

        return code
