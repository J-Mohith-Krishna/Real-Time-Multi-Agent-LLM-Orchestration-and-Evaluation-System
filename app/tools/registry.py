from app.schemas.tools import ToolName
from app.tools.base import Tool
from app.tools.database import DatabaseLookupTool
from app.tools.reflection import SelfReflectionTool
from app.tools.sandbox import PythonSandboxTool
from app.tools.web_search import WebSearchTool


def build_tool_registry() -> dict[ToolName, Tool]:
    return {
        ToolName.WEB_SEARCH: WebSearchTool(),
        ToolName.PYTHON_SANDBOX: PythonSandboxTool(),
        ToolName.DATABASE_LOOKUP: DatabaseLookupTool(),
        ToolName.SELF_REFLECTION: SelfReflectionTool(),
    }

