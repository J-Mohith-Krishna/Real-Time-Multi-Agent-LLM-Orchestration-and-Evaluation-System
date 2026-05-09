import json
import sqlite3
from pathlib import Path

from app.core.time import utc_now
from app.evaluation.storage import DEFAULT_EVAL_DB
from app.prompts.schemas import PromptProposal, ReEvaluationResult


class PromptProposalStore:
    def __init__(self, db_path: Path = DEFAULT_EVAL_DB) -> None:
        self.db_path = db_path
        self._ensure_database()

    def save_proposal(self, proposal: PromptProposal) -> None:
        payload = proposal.model_dump(mode="json")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO prompt_proposals(
                    proposal_id,
                    evaluation_run_id,
                    prompt_id,
                    status,
                    created_at,
                    reviewed_at,
                    proposal_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    proposal.proposal_id,
                    proposal.evaluation_run_id,
                    proposal.prompt_id,
                    proposal.status,
                    proposal.created_at.isoformat(),
                    proposal.reviewed_at.isoformat() if proposal.reviewed_at else None,
                    json.dumps(payload, sort_keys=True),
                ),
            )
            connection.commit()

    def load_proposal(self, proposal_id: str) -> PromptProposal:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT proposal_json FROM prompt_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
        if not row:
            raise ValueError(f"Unknown prompt proposal id: {proposal_id}")
        return PromptProposal.model_validate_json(row[0])

    def update_proposal(self, proposal: PromptProposal) -> None:
        payload = proposal.model_dump(mode="json")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                UPDATE prompt_proposals
                SET status = ?, reviewed_at = ?, proposal_json = ?
                WHERE proposal_id = ?
                """,
                (
                    proposal.status,
                    proposal.reviewed_at.isoformat() if proposal.reviewed_at else None,
                    json.dumps(payload, sort_keys=True),
                    proposal.proposal_id,
                ),
            )
            connection.commit()

    def save_re_evaluation(self, result: ReEvaluationResult) -> None:
        payload = result.model_dump(mode="json")
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO prompt_re_evaluations(
                    re_evaluation_id,
                    proposal_id,
                    before_evaluation_run_id,
                    after_evaluation_run_id,
                    created_at,
                    result_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    result.re_evaluation_id,
                    result.proposal_id,
                    result.before_evaluation_run_id,
                    result.after_evaluation_run_id,
                    result.created_at.isoformat(),
                    json.dumps(payload, sort_keys=True),
                ),
            )
            connection.commit()

    def list_proposals(self, limit: int = 20) -> list[PromptProposal]:
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT proposal_json
                FROM prompt_proposals
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [PromptProposal.model_validate_json(row[0]) for row in rows]

    def _ensure_database(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    evaluation_run_id TEXT NOT NULL,
                    prompt_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    proposal_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_re_evaluations (
                    re_evaluation_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    before_evaluation_run_id TEXT NOT NULL,
                    after_evaluation_run_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )
            connection.commit()

