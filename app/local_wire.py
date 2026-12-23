"""Compact specialist response contract for the experimental local v3 candidate."""
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from .schemas import AgentOutput, EvidenceClaim, LocalEvidenceSpecialistOutput

VERSION = "medagentx-local-structured-v3"
SPECIALIST_OUTPUT_CAP = 768
Short = Annotated[str, StringConstraints(min_length=1, max_length=150, strip_whitespace=True)]
Narrative = Annotated[str, StringConstraints(min_length=1, max_length=260, strip_whitespace=True)]
EvidenceID = Annotated[str, StringConstraints(pattern=r"^(ev|kg)-[a-f0-9]{24}$")]


class Observation(AgentOutput):
    text: Short
    refs: list[EvidenceID] = Field(max_length=3)


class CompactSpecialistOutput(AgentOutput):
    role: Short
    summary: Narrative
    rationale: Narrative
    risk: Literal["LOW", "MODERATE", "HIGH", "UNCERTAIN"]
    status: Literal["evidence_supported", "tentative", "insufficient"]
    possibilities: list[Observation] = Field(max_length=4)
    findings: list[Observation] = Field(max_length=6)
    gaps: list[Short] = Field(max_length=6)
    limits: list[Short] = Field(max_length=6)

    def canonical(self) -> LocalEvidenceSpecialistOutput:
        if any(len(set(row.refs)) != len(row.refs) for row in self.possibilities + self.findings):
            raise ValueError("A structured statement repeats an evidence identifier.")
        if len({row.text for row in self.possibilities}) != len(self.possibilities):
            raise ValueError("The differential repeats a possibility.")
        return LocalEvidenceSpecialistOutput(
            specialist=self.role,
            assessment=self.summary,
            rationale=self.rationale,
            risk_level=self.risk,
            differential_status=self.status,
            possible_conditions=[row.text for row in self.possibilities],
            supporting_findings=[row.text for row in self.findings],
            missing_information=self.gaps,
            limitations=self.limits,
            evidence_supported_conditions=[EvidenceClaim(statement=row.text, evidence_ids=row.refs)
                                           for row in self.possibilities if row.refs],
            evidence_supported_findings=[EvidenceClaim(statement=row.text, evidence_ids=row.refs)
                                         for row in self.findings if row.refs],
        )


COMPACT_SPECIALIST_PROMPT = """
Return one concise JSON object. Use the assigned role. Summary states the main assessment;
rationale explains why without repeating the findings. Include relevant safety concerns,
opposing findings, uncertainty and missing facts. Keep negative observations explicit.
For each provisional possibility or finding, write its text once. Refs are only exact
IDs that support that statement. Leave refs empty for tentative statements without
support. Discuss conflicting evidence explicitly with the supporting IDs for each
finding. Graph edges are background associations and never patient diagnoses.
Use status insufficient with empty possibilities and specific gaps if you cannot give
a defensible differential. Use tentative for possible explanations needing evidence.
Use evidence_supported only when a scoped source supports a provisional possibility.
Keep limitations and gaps short. Never invent patient facts.
"""
