import json
import sqlite3
from pathlib import Path

from app.evaluation.schemas import EvalRunRecord


DEFAULT_EVAL_DB = Path(__file__).resolve().parent / "evaluation.sqlite3"


class EvaluationStorage:
    def __init__(self, db_path: Path = DEFAULT_EVAL_DB) -> None:
        self.db_path = db_path
        self._ensure_database()

    def save_run(self, record: EvalRunRecord) -> None:
        payload = record.model_dump(mode="json")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO evaluation_runs(
                    evaluation_run_id,
                    timestamp,
                    system_version,
                    summary_json,
                    record_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.evaluation_run_id,
                    record.timestamp.isoformat(),
                    record.system_version,
                    json.dumps(payload["summary"], sort_keys=True),
                    json.dumps(payload, sort_keys=True),
                ),
            )
            for case_result in record.case_results:
                connection.execute(
                    """
                    INSERT INTO evaluation_case_results(
                        evaluation_run_id,
                        test_case_id,
                        category,
                        average_score,
                        result_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        record.evaluation_run_id,
                        case_result.test_case.id,
                        case_result.test_case.category,
                        case_result.average_score,
                        json.dumps(case_result.model_dump(mode="json"), sort_keys=True),
                    ),
                )
            connection.commit()

    def load_run(self, evaluation_run_id: str) -> EvalRunRecord:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT record_json FROM evaluation_runs WHERE evaluation_run_id = ?",
                (evaluation_run_id,),
            ).fetchone()
        if not row:
            raise ValueError(f"Unknown evaluation run id: {evaluation_run_id}")
        return EvalRunRecord.model_validate_json(row[0])

    def list_runs(self, limit: int = 20) -> list[dict[str, object]]:
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT evaluation_run_id, timestamp, system_version, summary_json
                FROM evaluation_runs
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "evaluation_run_id": row[0],
                "timestamp": row[1],
                "system_version": row[2],
                "summary": json.loads(row[3]),
            }
            for row in rows
        ]

    def _ensure_database(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    evaluation_run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    system_version TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    evaluation_run_id TEXT NOT NULL,
                    test_case_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    average_score REAL NOT NULL,
                    result_json TEXT NOT NULL,
                    FOREIGN KEY(evaluation_run_id) REFERENCES evaluation_runs(evaluation_run_id)
                )
                """
            )
            connection.commit()

