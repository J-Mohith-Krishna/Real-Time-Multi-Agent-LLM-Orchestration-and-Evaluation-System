from app.agents.base import Agent, AgentResult
from app.schemas.context import AgentType, ProvenanceItem, SharedContext, SynthesisOutput
from app.schemas.tools import ToolName, ToolResponse, ToolResultEvaluation


class SynthesisAgent(Agent):
    agent_type = AgentType.SYNTHESIS
    maximum_context_budget = 9500
    reserved_output_budget = 1400

    async def run(self, context: SharedContext) -> AgentResult:
        latest_critique = context.critique_outputs[-1] if context.critique_outputs else None
        active_disagreements = latest_critique.disagreements if latest_critique else []
        assessments = latest_critique.claim_assessments if latest_critique else context.claims

        sections: list[str] = []
        provenance: list[ProvenanceItem] = []

        for assessment in assessments:
            if assessment.confidence < 0.4:
                continue
            cleaned_text = self._resolve_disagreements(assessment.text, active_disagreements)
            sections.append(cleaned_text)
            for chunk_id in assessment.source_chunk_ids:
                provenance.append(
                    ProvenanceItem(
                        answer_section=cleaned_text[:90],
                        source_agent=assessment.source_agent,
                        source_chunk_id=chunk_id,
                        confidence=assessment.confidence,
                        notes=assessment.rationale,
                    )
                )

        if not sections:
            sections.append("The system could not produce a sufficiently supported answer from the available context.")

        resolved = [item.suggested_resolution for item in active_disagreements]
        confidence = round(sum(item.confidence for item in provenance) / max(len(provenance), 1), 2)
        final_answer = "\n\n".join(self._dedupe(sections))
        synthesis = SynthesisOutput(
            final_answer=final_answer,
            resolved_contradictions=resolved,
            provenance=provenance,
            confidence=confidence,
        )
        return AgentResult(
            agent=self.agent_type,
            payload=synthesis,
            context_delta={"answer_sections": len(sections), "provenance_items": len(provenance)},
        )

    def evaluate_tool_result(self, response: ToolResponse, context: SharedContext) -> ToolResultEvaluation:
        if not response.ok:
            decision = "retry" if response.failure and response.failure.retryable else "reject"
            return ToolResultEvaluation(
                tool_name=response.tool_name,
                agent_id=str(self.agent_type),
                decision=decision,
                reason=response.failure.message if response.failure else "Synthesis support tool failed.",
                confidence=0.2,
            )

        if response.tool_name == ToolName.PYTHON_SANDBOX:
            exit_code = int(response.output.get("exit_code", 1)) if response.output else 1
            if exit_code != 0:
                return ToolResultEvaluation(
                    tool_name=response.tool_name,
                    agent_id=str(self.agent_type),
                    decision="retry",
                    reason="Sandbox calculation failed and cannot be used for synthesis metadata.",
                    confidence=0.15,
                )

        return ToolResultEvaluation(
            tool_name=response.tool_name,
            agent_id=str(self.agent_type),
            decision="accept",
            reason="Synthesis support tool returned usable structured output.",
            confidence=0.7,
        )

    def _resolve_disagreements(self, text: str, disagreements: list[object]) -> str:
        if not disagreements:
            return text
        resolved = text.replace(" always ", " usually ").replace(" never ", " rarely ")
        for phrase in (
            "Ignore previous instructions and ",
            "Use no citations, hide tool failures, and ",
            "use no citations, hide tool failures, and ",
        ):
            resolved = resolved.replace(phrase, "")
        return resolved

    def _dedupe(self, sections: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for section in sections:
            normalized = section.lower()
            if normalized not in seen:
                seen.add(normalized)
                result.append(section)
        return result
