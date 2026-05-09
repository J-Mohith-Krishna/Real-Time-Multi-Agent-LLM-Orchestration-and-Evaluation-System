import re

from app.agents.base import Agent, AgentResult
from app.core.tokens import estimate_text_tokens
from app.schemas.budget import CompressionPolicy, CompressionResult
from app.schemas.context import AgentType, SharedContext


class CompressionAgent(Agent):
    agent_type = AgentType.COMPRESSION
    maximum_context_budget = 2048
    reserved_output_budget = 256

    async def run(self, context: SharedContext) -> AgentResult:
        policy = CompressionPolicy()
        result = self.compress(context, policy)
        return AgentResult(
            agent=self.agent_type,
            payload=result,
            context_delta={"compressed_tokens": result.compressed_tokens},
        )

    def compress(self, context: SharedContext, policy: CompressionPolicy) -> CompressionResult:
        history = context.conversational_history
        before_tokens = sum(estimate_text_tokens(item) for item in history)
        if not history:
            return CompressionResult(
                before_tokens=0,
                after_tokens=0,
                compressed_tokens=0,
                summary=context.compressed_context_summary or "",
                preserved_structured_fields=policy.preserve_structured_fields,
                lossy_fields=[],
            )

        summary = self._summarize(history, policy.max_summary_tokens)
        after_tokens = estimate_text_tokens(summary)
        return CompressionResult(
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            compressed_tokens=max(before_tokens - after_tokens, 0),
            summary=summary,
            preserved_structured_fields=policy.preserve_structured_fields,
            lossy_fields=policy.lossy_allowed_fields,
        )

    def _summarize(self, items: list[str], max_tokens: int) -> str:
        text = " ".join(items)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""

        sentences = re.split(r"(?<=[.!?])\s+", text)
        selected: list[str] = []
        used = 0
        for sentence in sentences:
            tokens = estimate_text_tokens(sentence)
            if used + tokens > max_tokens:
                break
            selected.append(sentence)
            used += tokens
        return " ".join(selected) or text[: max_tokens * 4]
