import re
from uuid import uuid4

from app.agents.base import Agent, AgentResult
from app.schemas.context import AgentType, SharedContext, Subtask


class DecompositionAgent(Agent):
    agent_type = AgentType.DECOMPOSITION
    maximum_context_budget = 3500
    reserved_output_budget = 700

    async def run(self, context: SharedContext) -> AgentResult:
        query = context.query.strip()
        clauses = self._split_query(query)
        subtasks: list[Subtask] = []

        for index, clause in enumerate(clauses):
            task_type = self._classify(clause)
            depends_on = [subtasks[-1].id] if subtasks and task_type in {"recommendation", "evaluation"} else []
            status = "ready" if not depends_on else "blocked"
            subtasks.append(
                Subtask(
                    id=f"task-{index + 1}-{uuid4().hex[:6]}",
                    title=self._title_for(clause, task_type),
                    task_type=task_type,
                    description=clause,
                    depends_on=depends_on,
                    status=status,
                )
            )

        if len(subtasks) == 1 and self._is_ambiguous(query):
            base_id = subtasks[0].id
            subtasks.append(
                Subtask(
                    id=f"task-2-{uuid4().hex[:6]}",
                    title="Clarify decision criteria",
                    task_type="explanation",
                    description="Identify assumptions, constraints, and success criteria needed to answer the query.",
                    depends_on=[base_id],
                    status="blocked",
                )
            )

        return AgentResult(
            agent=self.agent_type,
            payload=subtasks,
            context_delta={"subtasks_added": len(subtasks), "dependency_edges": sum(len(t.depends_on) for t in subtasks)},
        )

    def _split_query(self, query: str) -> list[str]:
        parts = [part.strip(" .") for part in re.split(r"\b(?:and then|then|;|\?)\b|,", query, flags=re.I)]
        parts = [part for part in parts if len(part) > 8]
        return parts or [query]

    def _classify(self, text: str) -> str:
        lowered = text.lower()
        if any(word in lowered for word in ("compare", "versus", "vs", "tradeoff")):
            return "comparison"
        if any(word in lowered for word in ("recommend", "should", "plan")):
            return "recommendation"
        if any(word in lowered for word in ("evaluate", "metric", "benchmark", "test")):
            return "evaluation"
        if any(word in lowered for word in ("find", "retrieve", "source", "evidence")):
            return "fact_lookup"
        return "explanation"

    def _title_for(self, clause: str, task_type: str) -> str:
        cleaned = re.sub(r"\s+", " ", clause).strip()
        clipped = cleaned[:72].rstrip()
        return f"{task_type.replace('_', ' ').title()}: {clipped}"

    def _is_ambiguous(self, query: str) -> bool:
        return len(query.split()) > 16 and not any(marker in query.lower() for marker in ("because", "using", "for"))
