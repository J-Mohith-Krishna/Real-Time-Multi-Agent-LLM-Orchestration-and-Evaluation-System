import argparse
import json
from collections import defaultdict

from app.core.logging import configure_logging, get_logger
from app.evaluation.schemas import EvalRunRecord, RegressionDelta
from app.evaluation.storage import EvaluationStorage

logger = get_logger(__name__)


class EvaluationDiff:
    def compare(self, before: EvalRunRecord, after: EvalRunRecord) -> dict[str, object]:
        before_scores = self._index_scores(before)
        after_scores = self._index_scores(after)
        deltas: list[RegressionDelta] = []

        for key, before_score in before_scores.items():
            if key not in after_scores:
                continue
            after_score = after_scores[key]
            delta = round(after_score["score"] - before_score["score"], 3)
            deltas.append(
                RegressionDelta(
                    test_case_id=key[0],
                    dimension=key[1],
                    before_score=before_score["score"],
                    after_score=after_score["score"],
                    delta=delta,
                    regression=delta < -0.05,
                    justification=after_score["justification"],
                )
            )

        regressions = [item for item in deltas if item.regression]
        improvements = [item for item in deltas if item.delta > 0.05]
        summary = {
            "before_run_id": before.evaluation_run_id,
            "after_run_id": after.evaluation_run_id,
            "before_overall": before.summary.overall_average,
            "after_overall": after.summary.overall_average,
            "overall_delta": round(after.summary.overall_average - before.summary.overall_average, 3),
            "regression_count": len(regressions),
            "improvement_count": len(improvements),
            "regressions": [item.model_dump() for item in regressions],
            "improvements": [item.model_dump() for item in improvements],
            "metric_deltas": [item.model_dump() for item in deltas],
            "category_deltas": self._category_deltas(before, after),
        }
        logger.info("evaluation_diff", extra={"event": "evaluation_diff", "context": summary})
        return summary

    def to_markdown(self, diff: dict[str, object]) -> str:
        lines = [
            f"# Evaluation Diff",
            "",
            f"Before: `{diff['before_run_id']}`",
            f"After: `{diff['after_run_id']}`",
            f"Overall delta: `{diff['overall_delta']}`",
            "",
            "## Regressions",
        ]
        regressions = diff.get("regressions", [])
        if not regressions:
            lines.append("No regressions beyond threshold.")
        else:
            for item in regressions:
                lines.append(f"- `{item['test_case_id']}` `{item['dimension']}`: {item['before_score']} -> {item['after_score']} ({item['delta']})")
        lines.append("")
        lines.append("## Improvements")
        improvements = diff.get("improvements", [])
        if not improvements:
            lines.append("No improvements beyond threshold.")
        else:
            for item in improvements:
                lines.append(f"- `{item['test_case_id']}` `{item['dimension']}`: {item['before_score']} -> {item['after_score']} ({item['delta']})")
        return "\n".join(lines)

    def _index_scores(self, record: EvalRunRecord) -> dict[tuple[str, str], dict[str, object]]:
        indexed = {}
        for result in record.case_results:
            for score in result.scores:
                indexed[(result.test_case.id, score.dimension)] = {
                    "score": score.score,
                    "justification": score.justification,
                }
        return indexed

    def _category_deltas(self, before: EvalRunRecord, after: EvalRunRecord) -> dict[str, float]:
        before_categories = {item.category: item.average_score for item in before.summary.category_summaries}
        after_categories = {item.category: item.average_score for item in after.summary.category_summaries}
        return {
            category: round(after_categories[category] - before_categories[category], 3)
            for category in sorted(set(before_categories) & set(after_categories))
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two persisted evaluation runs.")
    parser.add_argument("before_run_id")
    parser.add_argument("after_run_id")
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args()
    configure_logging()
    storage = EvaluationStorage()
    diff = EvaluationDiff().compare(storage.load_run(args.before_run_id), storage.load_run(args.after_run_id))
    if args.format == "markdown":
        print(EvaluationDiff().to_markdown(diff))
    else:
        print(json.dumps(diff, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

