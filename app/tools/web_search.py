import re
from collections import Counter

from app.schemas.tools import SearchResult, SearchToolOutput, ToolName, ToolRequest, ToolStatus
from app.tools.base import Tool
from app.tools.failures import ToolFailureError, tool_failure


SEARCH_INDEX = [
    SearchResult(
        title="Vector Search for Support Assistants",
        url="mock://search/vector-support",
        snippet="Vector search helps support bots match paraphrased user questions to semantically similar knowledge base passages.",
        relevance_score=0.0,
    ),
    SearchResult(
        title="Keyword Search Strengths",
        url="mock://search/keyword-support",
        snippet="Keyword search is reliable for exact product names, IDs, error codes, and policy phrases.",
        relevance_score=0.0,
    ),
    SearchResult(
        title="Hybrid Retrieval Evaluation",
        url="mock://search/hybrid-evaluation",
        snippet="Hybrid retrieval should be evaluated with recall, groundedness, citation accuracy, latency, and escalation outcomes.",
        relevance_score=0.0,
    ),
    SearchResult(
        title="Agent Tool Observability",
        url="mock://search/tool-observability",
        snippet="Tool calls should emit structured logs containing latency, input, output, retry count, and acceptance status.",
        relevance_score=0.0,
    ),
]


class WebSearchTool(Tool):
    tool_name = ToolName.WEB_SEARCH

    async def _execute(self, request: ToolRequest) -> dict[str, object]:
        query = str(request.input.get("query", "")).strip()
        if len(query) < 3:
            raise ValueError("Search query must contain at least three characters.")

        scored = [item.model_copy(update={"relevance_score": self._score(query, item)}) for item in SEARCH_INDEX]
        results = [item for item in sorted(scored, key=lambda item: item.relevance_score, reverse=True) if item.relevance_score >= 0.18]
        if not results:
            return self._empty_response(request, query)
        return SearchToolOutput(query=query, results=results[:4]).model_dump()

    def _empty_response(self, request: ToolRequest, query: str) -> dict[str, object]:
        failure = tool_failure(
            ToolStatus.EMPTY_RESULTS,
            "EMPTY_SEARCH_RESULTS",
            "Search returned no sufficiently relevant results.",
            True,
            query=query,
        )
        raise ToolFailureError(failure)

    def _score(self, query: str, result: SearchResult) -> float:
        query_terms = self._terms(query)
        text_terms = self._terms(f"{result.title} {result.snippet}")
        if not query_terms:
            return 0.0
        overlap = sum(min(query_terms[word], text_terms[word]) for word in query_terms)
        return round(min(1.0, overlap / max(len(query_terms), 1) + 0.12), 2)

    def _terms(self, text: str) -> Counter[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return Counter(word for word in words if len(word) > 2)
