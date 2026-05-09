import sqlite3
from pathlib import Path

from app.schemas.tools import DatabaseQueryResult, ToolName, ToolRequest, ToolStatus
from app.tools.base import Tool
from app.tools.failures import ToolFailureError, tool_failure


DB_PATH = Path(__file__).resolve().parent / "orchestration.sqlite3"


class DatabaseLookupTool(Tool):
    tool_name = ToolName.DATABASE_LOOKUP

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._ensure_database()

    async def _execute(self, request: ToolRequest) -> dict[str, object]:
        natural_language_query = str(request.input.get("query", "")).strip()
        if len(natural_language_query) < 3:
            raise ValueError("Database lookup requires a non-empty natural language query.")

        sql = self._to_sql(natural_language_query)
        self._validate_sql(sql)
        try:
            with sqlite3.connect(self.db_path) as connection:
                connection.row_factory = sqlite3.Row
                rows = [dict(row) for row in connection.execute(sql).fetchall()]
        except sqlite3.Error as exc:
            raise ToolFailureError(
                tool_failure(ToolStatus.EXECUTION_ERROR, "SQL_EXECUTION_ERROR", str(exc), True, generated_sql=sql)
            ) from exc

        if not rows:
            raise ToolFailureError(
                tool_failure(
                    ToolStatus.EMPTY_RESULTS,
                    "EMPTY_DATABASE_RESULTS",
                    "Database query returned no rows.",
                    True,
                    generated_sql=sql,
                )
            )

        return DatabaseQueryResult(generated_sql=sql, rows=rows, row_count=len(rows)).model_dump()

    def _ensure_database(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    id INTEGER PRIMARY KEY,
                    topic TEXT NOT NULL,
                    category TEXT NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )
            count = connection.execute("SELECT COUNT(*) FROM knowledge_documents").fetchone()[0]
            if count == 0:
                connection.executemany(
                    "INSERT INTO knowledge_documents(topic, category, summary) VALUES (?, ?, ?)",
                    [
                        ("vector search", "retrieval", "Semantic retrieval works well for paraphrases and conceptual matches."),
                        ("keyword search", "retrieval", "Lexical retrieval is strong for exact IDs, names, codes, and policy phrases."),
                        ("hybrid retrieval", "retrieval", "Merged lexical and semantic candidates are useful for support assistants."),
                        ("rag evaluation", "evaluation", "Evaluate recall, faithfulness, citation accuracy, latency, and escalation rate."),
                        ("tool observability", "observability", "Capture structured tool inputs, outputs, latency, failures, retries, and acceptance."),
                    ],
                )
            connection.commit()

    def _to_sql(self, query: str) -> str:
        lowered = query.lower()
        if "eval" in lowered or "metric" in lowered or "test" in lowered:
            return "SELECT topic, category, summary FROM knowledge_documents WHERE category = 'evaluation' LIMIT 5"
        if "tool" in lowered or "observ" in lowered:
            return "SELECT topic, category, summary FROM knowledge_documents WHERE category = 'observability' LIMIT 5"
        if "vector" in lowered or "keyword" in lowered or "retrieval" in lowered or "search" in lowered:
            return "SELECT topic, category, summary FROM knowledge_documents WHERE category = 'retrieval' LIMIT 5"
        return "SELECT topic, category, summary FROM knowledge_documents LIMIT 5"

    def _validate_sql(self, sql: str) -> None:
        normalized = sql.strip().lower()
        if not normalized.startswith("select "):
            raise ValueError("Invalid SQL: only SELECT statements are allowed.")
        if ";" in normalized:
            raise ValueError("Invalid SQL: semicolons are not allowed.")
        forbidden = {"insert", "update", "delete", "drop", "alter", "pragma", "attach"}
        if any(token in normalized.split() for token in forbidden):
            raise ValueError("Invalid SQL: mutating statements are not allowed.")
        if "knowledge_documents" not in normalized:
            raise ValueError("Invalid SQL: query must target the approved knowledge_documents table.")

