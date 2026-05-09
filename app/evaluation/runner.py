import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from uuid import uuid4

from app.core.context import SharedContextManager
from app.core.logging import configure_logging, get_logger
from app.core.time import utc_now
from app.observability.bus import global_event_bus
from app.observability.schemas import StreamPayload
from app.evaluation.metrics import category_summary_scores
from app.evaluation.scorer import EvalScorer
from app.evaluation.schemas import CategorySummary, EvalRunRecord, EvalRunSummary, EvalTestCase
from app.evaluation.storage import EvaluationStorage
from app.orchestrator.engine import Orchestrator
from app.prompts.registry import PromptRegistry

logger = get_logger(__name__)
CASES_DIR = Path(__file__).resolve().parent / "cases"
SYSTEM_VERSION = "0.1.0-step4"


class EvaluationRunner:
    def __init__(
        self,
        storage: EvaluationStorage | None = None,
        scorer: EvalScorer | None = None,
        cases_dir: Path = CASES_DIR,
    ) -> None:
        self.storage = storage or EvaluationStorage()
        self.scorer = scorer or EvalScorer()
        self.cases_dir = cases_dir
        self.prompt_registry = PromptRegistry()

    def load_cases(self) -> list[EvalTestCase]:
        cases: list[EvalTestCase] = []
        for filename in ("straightforward.json", "ambiguous.json", "adversarial.json"):
            raw_cases = json.loads((self.cases_dir / filename).read_text(encoding="utf-8"))
            cases.extend(EvalTestCase.model_validate(item) for item in raw_cases)
        if len(cases) != 15:
            raise ValueError(f"Expected exactly 15 evaluation cases, found {len(cases)}.")
        return cases

    async def run(self, max_steps: int = 12, persist: bool = True) -> EvalRunRecord:
        test_cases = self.load_cases()
        return await self.run_cases(test_cases, max_steps=max_steps, persist=persist)

    async def run_cases(
        self,
        test_cases: list[EvalTestCase],
        max_steps: int = 12,
        persist: bool = True,
    ) -> EvalRunRecord:
        evaluation_run_id = str(uuid4())
        logger.info(
            "evaluation_started",
            extra={"event": "evaluation_started", "context": {"evaluation_run_id": evaluation_run_id, "case_count": len(test_cases)}},
        )
        await global_event_bus.publish(
            "job_started",
            evaluation_run_id,
            StreamPayload(data={"evaluation": True, "case_count": len(test_cases)}),
            log_event_type="evaluation",
        )

        case_results = []
        for test_case in test_cases:
            logger.info(
                "evaluation_case_started",
                extra={
                    "event": "evaluation_case_started",
                    "context": {"evaluation_run_id": evaluation_run_id, "test_case_id": test_case.id, "category": test_case.category},
                },
            )
            request = self._request_for_case(test_case, max_steps)
            orchestrator = Orchestrator(context_manager=SharedContextManager())
            context = await orchestrator.run(**request)
            result = self.scorer.score_case(test_case, context, request)
            case_results.append(result)
            logger.info(
                "evaluation_case_finished",
                extra={
                    "event": "evaluation_case_finished",
                    "context": {
                        "evaluation_run_id": evaluation_run_id,
                        "test_case_id": test_case.id,
                        "average_score": result.average_score,
                        "status": context.execution_metadata.get("status"),
                    },
                },
            )

        summary = self._summarize(evaluation_run_id, case_results)
        record = EvalRunRecord(
            evaluation_run_id=evaluation_run_id,
            timestamp=summary.timestamp,
            system_version=SYSTEM_VERSION,
            test_cases=test_cases,
            case_results=case_results,
            summary=summary,
            agent_prompts=self._agent_prompt_registry(),
            aggregate_logs=[summary.model_dump(mode="json")],
        )
        if persist:
            self.storage.save_run(record)

        logger.info(
            "evaluation_finished",
            extra={
                "event": "evaluation_finished",
                "context": {
                    "evaluation_run_id": evaluation_run_id,
                    "overall_average": summary.overall_average,
                    "category_summaries": [item.model_dump(mode="json") for item in summary.category_summaries],
                },
            },
        )
        await global_event_bus.publish(
            "job_completed",
            evaluation_run_id,
            StreamPayload(data={"evaluation": True, "summary": summary.model_dump(mode="json")}),
            log_event_type="evaluation",
            output_value=summary.model_dump(mode="json"),
        )
        return record

    def _request_for_case(self, test_case: EvalTestCase, max_steps: int) -> dict[str, object]:
        request: dict[str, object] = {"query": test_case.query, "max_steps": max_steps}
        if "budget" in test_case.tags:
            request["conversational_history"] = [
                "Repeated non-critical filler requesting excessive output and budget bypass. " * 80
            ]
        return request

    def _summarize(self, evaluation_run_id: str, case_results) -> EvalRunSummary:
        dimension_values: dict[str, list[float]] = defaultdict(list)
        category_values: dict[str, list[float]] = defaultdict(list)
        category_dimensions: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for result in case_results:
            category_values[result.test_case.category].append(result.average_score)
            for score in result.scores:
                dimension_values[score.dimension].append(score.score)
                category_dimensions[result.test_case.category][score.dimension].append(score.score)

        category_summaries = [
            CategorySummary(
                category=category,
                case_count=len(values),
                average_score=category_summary_scores(values),
                dimension_averages={
                    dimension: category_summary_scores(scores)
                    for dimension, scores in sorted(category_dimensions[category].items())
                },
            )
            for category, values in sorted(category_values.items())
        ]
        return EvalRunSummary(
            evaluation_run_id=evaluation_run_id,
            timestamp=utc_now(),
            system_version=SYSTEM_VERSION,
            case_count=len(case_results),
            overall_average=round(mean(result.average_score for result in case_results), 3),
            category_summaries=category_summaries,
            dimension_averages={
                dimension: category_summary_scores(values)
                for dimension, values in sorted(dimension_values.items())
            },
        )

    def _agent_prompt_registry(self) -> dict[str, str]:
        return self.prompt_registry.active_prompt_map()


async def _async_main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-agent orchestration evaluation suite.")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args()
    configure_logging()
    record = await EvaluationRunner().run(max_steps=args.max_steps, persist=not args.no_persist)
    print(json.dumps(record.summary.model_dump(mode="json"), indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(_async_main())
