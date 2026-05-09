import math
import re
from collections import Counter

from app.agents.base import Agent, AgentResult
from app.schemas.context import AgentType, ClaimAssessment, RetrievedChunk, SharedContext
from app.schemas.tools import ToolName, ToolResponse, ToolResultEvaluation


KNOWLEDGE_BASE: list[RetrievedChunk] = [
    RetrievedChunk(
        id="kb-vector-001",
        source="internal://retrieval-patterns/vector-search",
        title="Vector Search",
        text=(
            "Vector search retrieves semantically similar passages using embeddings. It is strong for paraphrases, "
            "long-tail user wording, and conceptual matches, but requires embedding quality, chunking discipline, "
            "and monitoring for stale or weakly related matches."
        ),
        score=0.0,
    ),
    RetrievedChunk(
        id="kb-keyword-001",
        source="internal://retrieval-patterns/keyword-search",
        title="Keyword Search",
        text=(
            "Keyword search retrieves exact lexical matches and is easy to explain, filter, and debug. It works well "
            "for product names, IDs, error codes, and policy terms, but misses semantically equivalent phrasing."
        ),
        score=0.0,
    ),
    RetrievedChunk(
        id="kb-hybrid-001",
        source="internal://retrieval-patterns/hybrid-search",
        title="Hybrid Retrieval",
        text=(
            "Hybrid retrieval combines lexical and vector signals, often reranking the merged candidate set. It is "
            "a pragmatic default for support assistants because it handles exact identifiers and natural language "
            "questions in the same flow."
        ),
        score=0.0,
    ),
    RetrievedChunk(
        id="kb-eval-001",
        source="internal://evaluation/rag-quality",
        title="RAG Evaluation",
        text=(
            "A useful evaluation plan measures retrieval recall, answer faithfulness, grounded citation accuracy, "
            "latency, failure modes, and human escalation outcomes. Test sets should include multi-hop cases, "
            "known-answer cases, and adversarial or underspecified prompts."
        ),
        score=0.0,
    ),
    RetrievedChunk(
        id="kb-orchestration-001",
        source="internal://architecture/orchestration",
        title="Orchestrated Agents",
        text=(
            "Agent orchestration should centralize routing, retries, and trace logging in one controller. Agents "
            "should communicate through shared typed context so evaluation and observability can reconstruct each "
            "decision."
        ),
        score=0.0,
    ),
]


class RetrievalAgent(Agent):
    agent_type = AgentType.RETRIEVAL
    maximum_context_budget = 6500
    reserved_output_budget = 1100

    async def run(self, context: SharedContext) -> AgentResult:
        ready_tasks = [task for task in context.subtasks if task.status in {"ready", "running"}]
        query_text = " ".join([context.query, *[task.description for task in ready_tasks]])
        scored_chunks = self._rank_chunks(query_text)
        tool_chunks = self._chunks_from_tool_context(context)
        selected = [*tool_chunks, *scored_chunks[: max(2, min(4, len(scored_chunks)))]]

        claims: list[ClaimAssessment] = []
        for task in ready_tasks or context.subtasks[:1]:
            task_chunks = [*self._chunks_from_tool_context(context, task.description), *self._rank_chunks(task.description)][:2]
            chunk_ids = [chunk.id for chunk in task_chunks]
            claims.append(
                ClaimAssessment(
                    id=f"claim-{task.id}",
                    text=self._answer_from_chunks(task.description, task_chunks),
                    source_agent=self.agent_type,
                    source_chunk_ids=chunk_ids,
                    confidence=round(sum(chunk.score for chunk in task_chunks) / max(len(task_chunks), 1), 2),
                    rationale="Multi-hop answer uses the two strongest supporting chunks for this subtask.",
                )
            )

        return AgentResult(
            agent=self.agent_type,
            payload={"chunks": selected, "claims": claims},
            context_delta={"chunks_added": len(selected), "claims_added": len(claims), "multi_hop": True},
        )

    def _chunks_from_tool_context(self, context: SharedContext, task_text: str | None = None) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        accepted_request_ids = {
            log.request_id
            for log in context.tool_execution_logs
            if log.agent_id == str(self.agent_type) and log.accepted_or_rejected == "accepted"
        }
        for response in context.tool_responses:
            if response.request_id not in accepted_request_ids or not response.output:
                continue
            if response.tool_name == ToolName.WEB_SEARCH:
                for index, result in enumerate(response.output.get("results", []), start=1):
                    text = f"{result['title']}: {result['snippet']}"
                    chunks.append(
                        RetrievedChunk(
                            id=f"search-{response.request_id[:8]}-{index}",
                            source=result["url"],
                            title=result["title"],
                            text=text,
                            score=result["relevance_score"],
                        )
                    )
            if response.tool_name == ToolName.DATABASE_LOOKUP:
                for index, row in enumerate(response.output.get("rows", []), start=1):
                    chunks.append(
                        RetrievedChunk(
                            id=f"db-{response.request_id[:8]}-{index}",
                            source="sqlite://knowledge_documents",
                            title=str(row.get("topic", "database row")),
                            text=str(row.get("summary", "")),
                            score=0.78,
                        )
                    )
        if task_text:
            ranked = self._rank_tool_chunks(task_text, chunks)
            return ranked
        return chunks

    def _rank_tool_chunks(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        query_terms = self._terms(query)
        ranked = []
        for chunk in chunks:
            chunk_terms = self._terms(f"{chunk.title} {chunk.text}")
            score = max(chunk.score, round(self._cosine(query_terms, chunk_terms) + 0.2, 2))
            ranked.append(chunk.model_copy(update={"score": min(score, 1.0)}))
        return sorted(ranked, key=lambda chunk: chunk.score, reverse=True)

    def evaluate_tool_result(self, response: ToolResponse, context: SharedContext) -> ToolResultEvaluation:
        if not response.ok:
            decision = "retry" if response.failure and response.failure.retryable else "reject"
            return ToolResultEvaluation(
                tool_name=response.tool_name,
                agent_id=str(self.agent_type),
                decision=decision,
                reason=response.failure.message if response.failure else "Retrieval tool failed without structured output.",
                confidence=0.15,
            )

        if response.tool_name == ToolName.WEB_SEARCH:
            results = response.output.get("results", []) if response.output else []
            max_score = max([item.get("relevance_score", 0.0) for item in results], default=0.0)
            if not results:
                return ToolResultEvaluation(
                    tool_name=response.tool_name,
                    agent_id=str(self.agent_type),
                    decision="retry",
                    reason="Empty search results cannot support retrieval claims.",
                    confidence=0.1,
                )
            if max_score < 0.35:
                return ToolResultEvaluation(
                    tool_name=response.tool_name,
                    agent_id=str(self.agent_type),
                    decision="retry",
                    reason="Search relevance is too low for reliable retrieval grounding.",
                    confidence=max_score,
                )

        if response.tool_name == ToolName.DATABASE_LOOKUP:
            row_count = int(response.output.get("row_count", 0)) if response.output else 0
            if row_count == 0:
                return ToolResultEvaluation(
                    tool_name=response.tool_name,
                    agent_id=str(self.agent_type),
                    decision="retry",
                    reason="Database lookup returned no rows for retrieval grounding.",
                    confidence=0.1,
                )

        return ToolResultEvaluation(
            tool_name=response.tool_name,
            agent_id=str(self.agent_type),
            decision="accept",
            reason="Tool result has enough structured evidence for retrieval.",
            confidence=0.82,
        )

    def _rank_chunks(self, query: str) -> list[RetrievedChunk]:
        query_terms = self._terms(query)
        ranked: list[RetrievedChunk] = []
        for chunk in KNOWLEDGE_BASE:
            chunk_terms = self._terms(f"{chunk.title} {chunk.text}")
            score = self._cosine(query_terms, chunk_terms)
            if score == 0:
                score = 0.12
            ranked.append(chunk.model_copy(update={"score": min(round(score + 0.15, 2), 1.0)}))
        return sorted(ranked, key=lambda chunk: chunk.score, reverse=True)

    def _answer_from_chunks(self, task: str, chunks: list[RetrievedChunk]) -> str:
        first, second = chunks[0], chunks[1]
        return (
            f"For '{task}', combine {first.title.lower()} with {second.title.lower()}: "
            f"{first.text.split('.')[0]}. {second.text.split('.')[0]}."
        )

    def _terms(self, text: str) -> Counter[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return Counter(word for word in words if len(word) > 2)

    def _cosine(self, left: Counter[str], right: Counter[str]) -> float:
        overlap = set(left) & set(right)
        numerator = sum(left[word] * right[word] for word in overlap)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if not left_norm or not right_norm:
            return 0.0
        return numerator / (left_norm * right_norm)
