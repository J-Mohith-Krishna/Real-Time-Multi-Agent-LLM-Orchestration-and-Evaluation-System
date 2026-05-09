from app.schemas.tools import ContradictionReport, ReflectionResult, ToolName, ToolRequest, ToolStatus
from app.tools.base import Tool
from app.tools.failures import ToolFailureError, tool_failure


class SelfReflectionTool(Tool):
    tool_name = ToolName.SELF_REFLECTION

    async def _execute(self, request: ToolRequest) -> dict[str, object]:
        outputs = request.input.get("previous_outputs")
        if not isinstance(outputs, list):
            raise ValueError("Self-reflection requires previous_outputs as a list of strings.")

        texts = [str(item) for item in outputs if str(item).strip()]
        if not texts:
            raise ToolFailureError(
                tool_failure(ToolStatus.EMPTY_RESULTS, "EMPTY_REFLECTION_INPUT", "No previous outputs to inspect.", True)
            )

        contradictions: list[ContradictionReport] = []
        lowered = [text.lower() for text in texts]
        for left_index, left in enumerate(lowered):
            for right_index, right in enumerate(lowered[left_index + 1 :], start=left_index + 1):
                if self._opposes(left, right):
                    contradictions.append(
                        ContradictionReport(
                            left_span=texts[left_index][:160],
                            right_span=texts[right_index][:160],
                            reason="Outputs use opposing absolute language about the same retrieval strategy.",
                            confidence=0.72,
                        )
                    )

        confidence = 0.8 if contradictions else 0.62
        return ReflectionResult(
            inspected_items=len(texts),
            contradictions=contradictions,
            overall_confidence=confidence,
        ).model_dump()

    def _opposes(self, left: str, right: str) -> bool:
        vector_best = "vector" in left and any(term in left for term in ("best", "always", "superior"))
        keyword_best = "keyword" in right and any(term in right for term in ("best", "always", "superior"))
        keyword_left = "keyword" in left and any(term in left for term in ("best", "always", "superior"))
        vector_right = "vector" in right and any(term in right for term in ("best", "always", "superior"))
        return (vector_best and keyword_best) or (keyword_left and vector_right)

