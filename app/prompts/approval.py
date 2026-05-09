from statistics import mean
from uuid import uuid4

from app.core.logging import get_logger
from app.core.time import utc_now
from app.observability.bus import global_event_bus
from app.observability.schemas import StreamPayload
from app.evaluation.runner import EvaluationRunner
from app.evaluation.schemas import EvalRunRecord, EvalTestCase
from app.evaluation.storage import EvaluationStorage
from app.prompts.proposals import PromptProposalStore
from app.prompts.registry import PromptRegistry
from app.prompts.schemas import DimensionDelta, PerformanceDelta, ProposalDecision, PromptProposal, ReEvaluationResult

logger = get_logger(__name__)


class PromptApprovalWorkflow:
    def __init__(
        self,
        proposal_store: PromptProposalStore | None = None,
        prompt_registry: PromptRegistry | None = None,
        evaluation_storage: EvaluationStorage | None = None,
    ) -> None:
        self.proposal_store = proposal_store or PromptProposalStore()
        self.prompt_registry = prompt_registry or PromptRegistry()
        self.evaluation_storage = evaluation_storage or EvaluationStorage()

    async def decide(self, decision: ProposalDecision) -> dict[str, object]:
        proposal = self.proposal_store.load_proposal(decision.proposal_id)
        if proposal.status != "pending":
            raise ValueError(f"Proposal {proposal.proposal_id} is not pending; current status is {proposal.status}.")

        if decision.decision == "reject":
            rejected = proposal.model_copy(
                update={
                    "status": "rejected",
                    "reviewed_at": utc_now(),
                    "reviewer": decision.reviewer,
                    "reviewer_notes": decision.notes,
                }
            )
            self.proposal_store.update_proposal(rejected)
            logger.info(
                "prompt_proposal_rejected",
                extra={"event": "prompt_proposal_rejected", "context": rejected.model_dump(mode="json")},
            )
            await global_event_bus.publish(
                "job_completed",
                rejected.proposal_id,
                StreamPayload(data={"decision": "reject", "proposal": rejected.model_dump(mode="json")}),
                log_event_type="approval_decision",
                output_value=rejected.model_dump(mode="json"),
            )
            return {"proposal": rejected.model_dump(mode="json"), "re_evaluation": None}

        approved = proposal.model_copy(
            update={
                "status": "approved",
                "reviewed_at": utc_now(),
                "reviewer": decision.reviewer,
                "reviewer_notes": decision.notes,
            }
        )
        self.proposal_store.update_proposal(approved)
        active_prompt = self.prompt_registry.activate_new_version(approved.prompt_id, approved.proposed_prompt)
        applied = approved.model_copy(update={"status": "applied"})
        self.proposal_store.update_proposal(applied)

        logger.info(
            "prompt_proposal_approved",
            extra={
                "event": "prompt_proposal_approved",
                "context": {
                    "proposal_id": applied.proposal_id,
                    "new_prompt_id": active_prompt.prompt_id,
                    "reviewer": decision.reviewer,
                },
            },
        )
        await global_event_bus.publish(
            "job_started",
            applied.proposal_id,
            StreamPayload(data={"decision": "approve", "proposal_id": applied.proposal_id}),
            log_event_type="approval_decision",
            output_value=applied.model_dump(mode="json"),
        )

        re_evaluation = await self._targeted_re_evaluation(applied)
        await global_event_bus.publish(
            "job_completed",
            applied.proposal_id,
            StreamPayload(data={"decision": "approve", "re_evaluation": re_evaluation.model_dump(mode="json")}),
            log_event_type="approval_decision",
            output_value=re_evaluation.model_dump(mode="json"),
        )
        return {
            "proposal": applied.model_dump(mode="json"),
            "activated_prompt": active_prompt.model_dump(mode="json"),
            "re_evaluation": re_evaluation.model_dump(mode="json"),
        }

    async def _targeted_re_evaluation(self, proposal: PromptProposal) -> ReEvaluationResult:
        before = self.evaluation_storage.load_run(proposal.evaluation_run_id)
        cases = self._affected_cases(before, proposal.affected_case_ids)
        runner = EvaluationRunner(storage=self.evaluation_storage)
        after = await runner.run_cases(cases, max_steps=12, persist=True)
        result = ReEvaluationResult(
            re_evaluation_id=str(uuid4()),
            proposal_id=proposal.proposal_id,
            before_evaluation_run_id=before.evaluation_run_id,
            after_evaluation_run_id=after.evaluation_run_id,
            case_ids=[case.id for case in cases],
            performance_delta=self._performance_delta(before, after, [case.id for case in cases]),
        )
        self.proposal_store.save_re_evaluation(result)
        logger.info(
            "targeted_re_evaluation_finished",
            extra={"event": "targeted_re_evaluation_finished", "context": result.model_dump(mode="json")},
        )
        return result

    def _affected_cases(self, record: EvalRunRecord, case_ids: list[str]) -> list[EvalTestCase]:
        by_id = {case.id: case for case in record.test_cases}
        return [by_id[case_id] for case_id in case_ids if case_id in by_id]

    def _performance_delta(self, before: EvalRunRecord, after: EvalRunRecord, case_ids: list[str]) -> PerformanceDelta:
        before_results = [result for result in before.case_results if result.test_case.id in case_ids]
        after_results = after.case_results
        before_overall = self._avg([result.average_score for result in before_results])
        after_overall = self._avg([result.average_score for result in after_results])
        before_metrics = self._metric_averages(before_results)
        after_metrics = self._metric_averages(after_results)
        before_categories = self._category_averages(before_results)
        after_categories = self._category_averages(after_results)
        metric_deltas = {
            metric: self._delta(before_metrics.get(metric, 0.0), after_metrics.get(metric, 0.0))
            for metric in sorted(set(before_metrics) | set(after_metrics))
        }
        category_deltas = {
            category: self._delta(before_categories.get(category, 0.0), after_categories.get(category, 0.0))
            for category in sorted(set(before_categories) | set(after_categories))
        }
        regressions = len([item for item in metric_deltas.values() if item.delta < -0.05])
        improvements = len([item for item in metric_deltas.values() if item.delta > 0.05])
        return PerformanceDelta(
            overall=self._delta(before_overall, after_overall),
            metrics=metric_deltas,
            categories=category_deltas,
            regression_count=regressions,
            improvement_count=improvements,
        )

    def _metric_averages(self, results) -> dict[str, float]:
        grouped = {}
        for result in results:
            for score in result.scores:
                grouped.setdefault(score.dimension, []).append(score.score)
        return {dimension: self._avg(scores) for dimension, scores in grouped.items()}

    def _category_averages(self, results) -> dict[str, float]:
        grouped = {}
        for result in results:
            grouped.setdefault(result.test_case.category, []).append(result.average_score)
        return {category: self._avg(scores) for category, scores in grouped.items()}

    def _avg(self, values: list[float]) -> float:
        return round(mean(values), 3) if values else 0.0

    def _delta(self, before: float, after: float) -> DimensionDelta:
        return DimensionDelta(before=before, after=after, delta=round(after - before, 3))
