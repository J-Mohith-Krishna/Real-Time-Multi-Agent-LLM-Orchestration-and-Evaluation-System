import asyncio
import hashlib
import json
from collections import defaultdict
from typing import Any

from app.core.tokens import estimate_text_tokens
from app.observability.schemas import ObservabilityLog, StreamEvent, StreamPayload
from app.observability.storage import ObservabilityStorage


class StreamEventBus:
    def __init__(self, storage: ObservabilityStorage | None = None) -> None:
        self.storage = storage or ObservabilityStorage()
        self._subscribers: dict[str, list[asyncio.Queue[StreamEvent]]] = defaultdict(list)
        self._sequences: dict[str, int] = defaultdict(int)

    async def publish(
        self,
        event_type: str,
        job_id: str,
        payload: StreamPayload | None = None,
        agent_id: str | None = None,
        log_event_type: str | None = None,
        input_value: Any = None,
        output_value: Any = None,
        latency_ms: float | None = None,
        token_count: int | None = None,
        context_tokens: int | None = None,
        policy_violation: str | None = None,
    ) -> StreamEvent:
        self._sequences[job_id] += 1
        sequence = self._sequences[job_id]
        event = StreamEvent(
            event_type=event_type,
            job_id=job_id,
            payload=payload or StreamPayload(agent_id=agent_id),
            sequence=sequence,
        )
        log = ObservabilityLog(
            job_id=job_id,
            agent_id=agent_id or event.payload.agent_id,
            event_type=log_event_type or self._log_type_for(event_type),
            input_hash=self._hash(input_value),
            output_hash=self._hash(output_value),
            latency_ms=latency_ms,
            token_count=token_count,
            context_tokens=context_tokens,
            policy_violation=policy_violation,
            metadata={
                "stream_event_type": event_type,
                "payload": event.payload.model_dump(mode="json"),
            },
            sequence=sequence,
        )
        self.storage.save_log(log)
        for queue in list(self._subscribers.get(job_id, [])):
            await queue.put(event)
        return event

    async def subscribe(self, job_id: str):
        queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
        self._subscribers[job_id].append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers[job_id].remove(queue)

    def register(self, job_id: str) -> asyncio.Queue[StreamEvent]:
        queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
        self._subscribers[job_id].append(queue)
        return queue

    def unregister(self, job_id: str, queue: asyncio.Queue[StreamEvent]) -> None:
        if queue in self._subscribers.get(job_id, []):
            self._subscribers[job_id].remove(queue)

    def _hash(self, value: Any) -> str | None:
        if value is None:
            return None
        encoded = json.dumps(value, default=str, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _log_type_for(self, event_type: str) -> str:
        if event_type == "routing_decision":
            return "routing"
        if event_type.startswith("tool_"):
            return "tool_call"
        if event_type == "retry":
            return "retry"
        if event_type in {"compression_triggered", "budget_update"}:
            return "compression" if event_type == "compression_triggered" else "orchestration"
        if event_type in {"token", "agent_started", "agent_completed", "critique_completed", "synthesis_completed"}:
            return "agent_output"
        return "orchestration"


global_event_bus = StreamEventBus()


def sse_format(event: StreamEvent) -> str:
    data = event.model_dump(mode="json")
    return f"event: {event.event_type}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"
