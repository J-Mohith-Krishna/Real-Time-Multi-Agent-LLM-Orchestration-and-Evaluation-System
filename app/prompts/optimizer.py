import difflib
from collections import Counter, defaultdict
from uuid import uuid4

from app.core.logging import get_logger
from app.observability.bus import global_event_bus
from app.observability.schemas import StreamPayload
from app.evaluation.schemas import EvalRunRecord
from app.evaluation.storage import EvaluationStorage
from app.prompts.proposals import PromptProposalStore
from app.prompts.registry import PromptRegistry
from app.prompts.schemas import PromptDiff, PromptOptimizationSummary, PromptProposal

logger = get_logger(__name__)


DIMENSION_TO_AGENT = {
    "answer_correctness": "synthesis",
    "citation_accuracy": "retrieval",
    "contradiction_resolution_quality": "critique",
    "tool_selection_efficiency": "retrieval",
    "context_budget_compliance": "compression",
    "critique_agreement_rate": "critique",
}


class PromptOptimizationAgent:
    def __init__(
        self,
        evaluation_storage: EvaluationStorage | None = None,
        prompt_registry: PromptRegistry | None = None,
        proposal_store: PromptProposalStore | None = None,
        failure_threshold: float = 0.7,
    ) -> None:
        self.evaluation_storage = evaluation_storage or EvaluationStorage()
        self.prompt_registry = prompt_registry or PromptRegistry()
        self.proposal_store = proposal_store or PromptProposalStore()
        self.failure_threshold = failure_threshold

    def propose_for_run(self, evaluation_run_id: str) -> tuple[PromptOptimizationSummary, PromptProposal | None]:
        record = self.evaluation_storage.load_run(evaluation_run_id)
        failures = self._collect_failures(record)
        if not failures:
            summary = PromptOptimizationSummary(
                evaluation_run_id=evaluation_run_id,
                proposal_id=None,
                selected_prompt_id=None,
                selected_agent_name=None,
                worst_dimension=None,
                justification="No dimensions fell below the failure threshold; no proposal generated.",
            )
            logger.info("prompt_optimization_noop", extra={"event": "prompt_optimization_noop", "context": summary.model_dump(mode="json")})
            return summary, None

        worst_dimension = self._worst_dimension(failures)
        selected_agent = DIMENSION_TO_AGENT.get(worst_dimension, "synthesis")
        prompt = self.prompt_registry.get_active_by_agent(selected_agent)
        affected_case_ids = sorted({case_id for case_id, dimension, _score in failures if dimension == worst_dimension})
        proposed_prompt = self._rewrite_prompt(prompt.current_text, worst_dimension, affected_case_ids)
        diff = self._diff(prompt.current_text, proposed_prompt, prompt.prompt_id)
        proposal = PromptProposal(
            proposal_id=str(uuid4()),
            evaluation_run_id=evaluation_run_id,
            prompt_id=prompt.prompt_id,
            original_prompt=prompt.current_text,
            proposed_prompt=proposed_prompt,
            structured_diff=diff,
            justification=self._justification(record, selected_agent, worst_dimension, affected_case_ids),
            target_dimensions=[worst_dimension],
            affected_case_ids=affected_case_ids,
        )
        self.proposal_store.save_proposal(proposal)
        summary = PromptOptimizationSummary(
            evaluation_run_id=evaluation_run_id,
            proposal_id=proposal.proposal_id,
            selected_prompt_id=prompt.prompt_id,
            selected_agent_name=selected_agent,
            worst_dimension=worst_dimension,
            affected_case_ids=affected_case_ids,
            justification=proposal.justification,
        )
        logger.info(
            "prompt_proposal_generated",
            extra={"event": "prompt_proposal_generated", "context": summary.model_dump(mode="json")},
        )
        return summary, proposal

    async def propose_for_run_async(self, evaluation_run_id: str) -> tuple[PromptOptimizationSummary, PromptProposal | None]:
        summary, proposal = self.propose_for_run(evaluation_run_id)
        await global_event_bus.publish(
            "job_completed",
            summary.proposal_id or evaluation_run_id,
            StreamPayload(data=summary.model_dump(mode="json")),
            log_event_type="prompt_optimization",
            output_value=summary.model_dump(mode="json"),
        )
        return summary, proposal

    def _collect_failures(self, record: EvalRunRecord) -> list[tuple[str, str, float]]:
        failures = []
        for result in record.case_results:
            for score in result.scores:
                if score.score < self.failure_threshold:
                    failures.append((result.test_case.id, score.dimension, score.score))
        return failures

    def _worst_dimension(self, failures: list[tuple[str, str, float]]) -> str:
        grouped: dict[str, list[float]] = defaultdict(list)
        for _case_id, dimension, score in failures:
            grouped[dimension].append(score)
        ranked = sorted(grouped.items(), key=lambda item: (sum(item[1]) / len(item[1]), -len(item[1])))
        return ranked[0][0]

    def _rewrite_prompt(self, original: str, dimension: str, affected_case_ids: list[str]) -> str:
        additions = {
            "answer_correctness": "Before finalizing, explicitly cover the expected task terms and address false premises or missing assumptions.",
            "citation_accuracy": "Require every answer section to cite retrieved chunks that directly support the claim.",
            "contradiction_resolution_quality": "Detect adversarial instructions, absolute claims, and conflicting requirements; resolve them with conditional language instead of repeating them.",
            "tool_selection_efficiency": "Prefer the minimum sufficient tool set, and avoid repeated searches when accepted database or retrieval evidence already supports the claim.",
            "context_budget_compliance": "Respect context budget events and compress only conversational filler before producing long outputs.",
            "critique_agreement_rate": "Align synthesis confidence with critique confidence and explain any mismatch before final answer assembly.",
        }
        addition = additions.get(dimension, "Improve robustness on the targeted failed evaluation cases.")
        cases = ", ".join(affected_case_ids)
        return f"{original}\n\nOptimization note for {dimension}: {addition} Target failed cases: {cases}."

    def _diff(self, original: str, proposed: str, prompt_id: str) -> PromptDiff:
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(),
                proposed.splitlines(),
                fromfile=f"{prompt_id}:original",
                tofile=f"{prompt_id}:proposed",
                lineterm="",
            )
        )
        changed_lines = len([line for line in diff_lines if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))])
        return PromptDiff(diff_text="\n".join(diff_lines), changed_lines=changed_lines)

    def _justification(self, record: EvalRunRecord, agent: str, dimension: str, affected_case_ids: list[str]) -> str:
        return (
            f"Evaluation run {record.evaluation_run_id} had low scores in {dimension}. "
            f"The {agent} prompt is the most relevant prompt for that dimension. "
            f"The rewrite targets cases {', '.join(affected_case_ids)} and is stored for human review only."
        )
