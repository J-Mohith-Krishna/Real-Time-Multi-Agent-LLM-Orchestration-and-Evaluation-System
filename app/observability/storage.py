import json
import sqlite3
from pathlib import Path

from app.evaluation.storage import DEFAULT_EVAL_DB
from app.observability.schemas import ExecutionTrace, ObservabilityLog, TraceStep


class ObservabilityStorage:
    def __init__(self, db_path: Path = DEFAULT_EVAL_DB) -> None:
        self.db_path = db_path
        self._ensure_database()

    def save_log(self, log: ObservabilityLog) -> None:
        payload = log.model_dump(mode="json")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO observability_logs(
                    job_id, sequence, timestamp, agent_id, event_type,
                    input_hash, output_hash, latency_ms, token_count,
                    context_tokens, policy_violation, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.job_id,
                    log.sequence,
                    log.timestamp.isoformat(),
                    log.agent_id,
                    log.event_type,
                    log.input_hash,
                    log.output_hash,
                    log.latency_ms,
                    log.token_count,
                    log.context_tokens,
                    log.policy_violation,
                    json.dumps(payload["metadata"], sort_keys=True),
                ),
            )
            connection.commit()

    def query_logs(
        self,
        job_id: str | None = None,
        event_type: str | None = None,
        agent_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[ObservabilityLog]:
        clauses = []
        params: list[object] = []
        if job_id:
            clauses.append("job_id = ?")
            params.append(job_id)
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if agent_id:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if start_time:
            clauses.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("timestamp <= ?")
            params.append(end_time)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                f"""
                SELECT job_id, sequence, timestamp, agent_id, event_type,
                       input_hash, output_hash, latency_ms, token_count,
                       context_tokens, policy_violation, metadata_json
                FROM observability_logs
                {where}
                ORDER BY sequence ASC, timestamp ASC
                """,
                params,
            ).fetchall()
        return [self._row_to_log(row) for row in rows]

    def execution_trace(self, job_id: str) -> ExecutionTrace:
        logs = self.query_logs(job_id=job_id)
        steps = [
            TraceStep(
                sequence=log.sequence,
                timestamp=log.timestamp,
                event_type=log.event_type,
                agent_id=log.agent_id,
                payload=log.metadata,
            )
            for log in logs
        ]
        status = "completed"
        if any(log.metadata.get("stream_event_type") == "error" for log in logs):
            status = "failed"
        elif not any(log.metadata.get("stream_event_type") == "job_completed" for log in logs):
            status = "running"
        return ExecutionTrace(job_id=job_id, status=status, steps=steps)

    def _ensure_database(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS observability_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT,
                    event_type TEXT NOT NULL,
                    input_hash TEXT,
                    output_hash TEXT,
                    latency_ms REAL,
                    token_count INTEGER,
                    context_tokens INTEGER,
                    policy_violation TEXT,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_observability_job ON observability_logs(job_id, sequence)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_observability_event ON observability_logs(event_type)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_observability_agent ON observability_logs(agent_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_observability_time ON observability_logs(timestamp)")
            connection.commit()

    def _row_to_log(self, row) -> ObservabilityLog:
        return ObservabilityLog(
            job_id=row[0],
            sequence=row[1],
            timestamp=row[2],
            agent_id=row[3],
            event_type=row[4],
            input_hash=row[5],
            output_hash=row[6],
            latency_ms=row[7],
            token_count=row[8],
            context_tokens=row[9],
            policy_violation=row[10],
            metadata=json.loads(row[11]),
        )

