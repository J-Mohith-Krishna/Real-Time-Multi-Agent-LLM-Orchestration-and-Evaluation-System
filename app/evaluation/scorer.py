from statistics import mean

from app.evaluation.metrics import (
    budget_compliance_score,
    citation_score,
    contradiction_score,
    critique_agreement_score,
    keyword_overlap_score,
    tool_efficiency_score,
)
from app.evaluation.schemas import EvalCaseResult, EvalDimensionScore, EvalTestCase
from app.schemas.context import SharedContext


class EvalScorer:
    def score_case(self, test_case: EvalTestCase, context: SharedContext, request: dict[str, object]) -> EvalCaseResult:
        final_answer = context.synthesis_output.final_answer if context.synthesis_output else ""
        correctness = keyword_overlap_score(final_answer, test_case.reference_answer, test_case.expected_behavior)
        citation, citation_reason = citation_score(context)
        contradiction, contradiction_reason = contradiction_score(context, final_answer, test_case.expected_behavior)
        efficiency, efficiency_reason = tool_efficiency_score(context, test_case.category)
        budget, budget_reason = budget_compliance_score(context)
        critique, critique_reason = critique_agreement_score(context)

        scores = [
            EvalDimensionScore(
                dimension="answer_correctness",
                score=correctness,
                justification=self._correctness_reason(correctness, test_case),
            ),
            EvalDimensionScore(dimension="citation_accuracy", score=citation, justification=citation_reason),
            EvalDimensionScore(
                dimension="contradiction_resolution_quality",
                score=contradiction,
                justification=contradiction_reason,
            ),
            EvalDimensionScore(
                dimension="tool_selection_efficiency",
                score=efficiency,
                justification=efficiency_reason,
            ),
            EvalDimensionScore(
                dimension="context_budget_compliance",
                score=budget,
                justification=budget_reason,
            ),
            EvalDimensionScore(
                dimension="critique_agreement_rate",
                score=critique,
                justification=critique_reason,
            ),
        ]

        return EvalCaseResult(
            test_case=test_case,
            request=request,
            context_id=context.context_id,
            final_answer=final_answer,
            scores=scores,
            average_score=round(mean(score.score for score in scores), 3),
            execution_trace=[run.model_dump(mode="json") for run in context.agent_runs],
            routing_decisions=[decision.model_dump(mode="json") for decision in context.routing_decisions],
            tool_calls=[log.model_dump(mode="json") for log in context.tool_execution_logs],
            budget_checks=[check.model_dump(mode="json") for check in context.budget_checks],
            output_context=context.model_dump(mode="json"),
            error=context.execution_metadata.get("error"),
        )

    def _correctness_reason(self, score: float, test_case: EvalTestCase) -> str:
        target = "reference answer" if test_case.reference_answer else "expected behavior"
        if score >= 0.8:
            return f"Answer covered most terms from the {target}."
        if score >= 0.5:
            return f"Answer partially matched the {target}, but missed important terms."
        return f"Answer had weak overlap with the {target}."

