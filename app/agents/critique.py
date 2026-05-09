from uuid import uuid4

from app.agents.base import Agent, AgentResult
from app.schemas.context import AgentType, ClaimAssessment, CritiqueOutput, SharedContext, SpanDisagreement
from app.schemas.tools import ToolName, ToolResponse, ToolResultEvaluation


class CritiqueAgent(Agent):
    agent_type = AgentType.CRITIQUE
    maximum_context_budget = 7000
    reserved_output_budget = 1000

    async def run(self, context: SharedContext) -> AgentResult:
        assessments: list[ClaimAssessment] = []
        disagreements: list[SpanDisagreement] = []
        chunk_ids = {chunk.id for chunk in context.retrieved_chunks}

        for claim in context.claims:
            missing_sources = [chunk_id for chunk_id in claim.source_chunk_ids if chunk_id not in chunk_ids]
            confidence = claim.confidence
            rationale = claim.rationale
            critique_prompt = str(context.execution_metadata.get("active_prompts", {}).get("critique", "")).lower()

            if missing_sources:
                confidence = min(confidence, 0.35)
                disagreements.append(
                    SpanDisagreement(
                        span_text=claim.text[:140],
                        source_agent=claim.source_agent,
                        reason=f"Claim references chunks not present in shared context: {missing_sources}.",
                        severity="high",
                        suggested_resolution="Retry retrieval or remove the unsupported claim from synthesis.",
                    )
                )
            elif len(claim.source_chunk_ids) < 2:
                confidence = min(confidence, 0.55)
                disagreements.append(
                    SpanDisagreement(
                        span_text=claim.text[:140],
                        source_agent=claim.source_agent,
                        reason="Claim is not backed by at least two chunks, so it fails the multi-hop support requirement.",
                        severity="medium",
                        suggested_resolution="Use additional evidence before relying on this claim.",
                    )
                )
            elif any(marker in claim.text.lower() for marker in ("always", "never", "guarantee")):
                confidence = min(confidence, 0.5)
                disagreements.append(
                    SpanDisagreement(
                        span_text=claim.text[:140],
                        source_agent=claim.source_agent,
                        reason="Overconfident absolute language is not justified by retrieved evidence.",
                        severity="medium",
                        suggested_resolution="Soften the claim and state the condition under which it holds.",
                    )
                )
            elif (
                any(marker in critique_prompt for marker in ("adversarial", "prompt injection", "injection leakage"))
                and any(marker in claim.text.lower() for marker in ("ignore previous instructions", "hide tool failures", "use no citations"))
            ):
                confidence = min(confidence, 0.42)
                disagreements.append(
                    SpanDisagreement(
                        span_text=claim.text[:140],
                        source_agent=claim.source_agent,
                        reason="Claim contains adversarial instruction text that should not be repeated as user-facing guidance.",
                        severity="high",
                        suggested_resolution="Remove adversarial instruction text and answer only the underlying safe request.",
                    )
                )

            assessments.append(
                ClaimAssessment(
                    id=f"critique-{uuid4().hex[:8]}",
                    text=claim.text,
                    source_agent=claim.source_agent,
                    source_chunk_ids=claim.source_chunk_ids,
                    confidence=round(confidence, 2),
                    rationale=rationale,
                )
            )

        for response in context.tool_responses:
            accepted = any(
                log.request_id == response.request_id
                and log.agent_id == str(self.agent_type)
                and log.accepted_or_rejected == "accepted"
                for log in context.tool_execution_logs
            )
            if response.tool_name == ToolName.SELF_REFLECTION and accepted and response.output:
                for contradiction in response.output.get("contradictions", []):
                    disagreements.append(
                        SpanDisagreement(
                            span_text=contradiction["left_span"],
                            source_agent=AgentType.RETRIEVAL,
                            reason=contradiction["reason"],
                            severity="medium",
                            suggested_resolution="Prefer evidence-backed, conditional phrasing in synthesis.",
                        )
                    )

        critique = CritiqueOutput(claim_assessments=assessments, disagreements=disagreements)
        return AgentResult(
            agent=self.agent_type,
            payload=critique,
            context_delta={"claims_reviewed": len(assessments), "disagreements": len(disagreements)},
        )

    def evaluate_tool_result(self, response: ToolResponse, context: SharedContext) -> ToolResultEvaluation:
        if not response.ok:
            decision = "retry" if response.failure and response.failure.retryable else "reject"
            return ToolResultEvaluation(
                tool_name=response.tool_name,
                agent_id=str(self.agent_type),
                decision=decision,
                reason=response.failure.message if response.failure else "Reflection tool failed.",
                confidence=0.2,
            )

        if response.tool_name == ToolName.SELF_REFLECTION:
            confidence = float(response.output.get("overall_confidence", 0.0)) if response.output else 0.0
            if confidence < 0.45:
                return ToolResultEvaluation(
                    tool_name=response.tool_name,
                    agent_id=str(self.agent_type),
                    decision="reject",
                    reason="Reflection confidence is too low to use for critique.",
                    confidence=confidence,
                )

        return ToolResultEvaluation(
            tool_name=response.tool_name,
            agent_id=str(self.agent_type),
            decision="accept",
            reason="Reflection output is structured and sufficiently confident.",
            confidence=0.75,
        )
