"""Structured contracts for the optional specialist synthesis stage."""

from dataclasses import dataclass
from math import isfinite
from typing import Annotated, Literal

from pydantic import Field, model_validator

from app.schemas import AgentOutput, EvidenceSpecialistOutput, Nonblank, PlannerOutput, SpecialistOutput

Mode = Literal["disabled", "deterministic", "single", "adaptive"]
MODES = ("disabled", "deterministic", "single", "adaptive")
ItemKind = Literal["hypothesis", "finding", "missing", "limitation", "evidence_interpretation"]
IssueKind = Literal["risk_difference", "explicit_contradiction", "potential_disagreement",
                    "missing_assessment", "missing_evidence", "missing_information", "uncertain_risk"]


@dataclass(frozen=True)
class ConsensusConfig:
    mode: Mode = "disabled"
    max_rounds: int = 1
    max_participants: int = 2
    max_debate_requests: int = 2
    synthesis_attempts: int = 1
    context_bytes: int = 16_384
    timeout_seconds: float = 45

    def __post_init__(self):
        limits = ((self.max_rounds, 0, 2), (self.max_participants, 2, 5), (self.max_debate_requests, 0, 12),
                  (self.synthesis_attempts, 1, 6), (self.context_bytes, 256, 65_536))
        if self.mode not in MODES or any(type(value) is not int or not low <= value <= high
                                         for value, low, high in limits):
            raise ValueError("Invalid consensus mode or bound.")
        if not isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 180:
            raise ValueError("Invalid consensus timeout.")


class EvidenceUse(AgentOutput):
    evidence_id: Nonblank
    specialist: Nonblank


class EvidenceReference(AgentOutput):
    evidence_id: Nonblank
    modality: Literal["text", "graph"]
    specialists: list[Nonblank] = Field(min_length=1)
    source: dict
    excerpt: str | None = None


class AssessmentInput(AgentOutput):
    specialist: Nonblank
    tasks: list[Nonblank]
    assessment: EvidenceSpecialistOutput | SpecialistOutput | None
    status: str
    reason: str | None = None
    evidence_status: dict[str, str]
    evidence_ids: list[Nonblank]
    attempt_count: int = 0


class ConsensusInput(AgentOutput):
    case_id: str | None = None
    patient_case: Nonblank
    planner: PlannerOutput
    assessments: list[AssessmentInput]
    evidence: list[EvidenceReference]

    @model_validator(mode="after")
    def validate_attribution(self):
        roles = [item.specialist for item in self.assessments]
        if roles != self.planner.selected_specialists:
            raise ValueError("Assessments must follow the selected canonical specialties.")
        registry = {item.evidence_id: set(item.specialists) for item in self.evidence}
        if len(registry) != len(self.evidence) or any(not value.issubset(roles) for value in registry.values()):
            raise ValueError("Evidence has duplicate identifiers or unknown owners.")
        for entry in self.assessments:
            if entry.assessment is not None and entry.assessment.specialist != entry.specialist:
                raise ValueError("The assessment belongs to a different specialist.")
            if any(entry.specialist not in registry.get(identifier, ()) for identifier in entry.evidence_ids):
                raise ValueError("The evidence is outside the specialist's context.")
        return self


class Contribution(AgentOutput):
    specialist: Nonblank
    original: Nonblank
    evidence: list[EvidenceUse] = Field(default_factory=list)


class Item(AgentOutput):
    id: Nonblank
    kind: ItemKind
    text: Nonblank
    contributions: list[Contribution] = Field(min_length=1)


class Issue(AgentOutput):
    id: Nonblank
    kind: IssueKind
    specialists: list[Nonblank]
    item_ids: list[Nonblank] = Field(default_factory=list)
    material: bool = False


class HypothesisContext(AgentOutput):
    hypothesis_id: Nonblank
    finding_ids: list[Nonblank]
    missing_ids: list[Nonblank]
    contradictory_ids: list[Nonblank]
    evidence: list[EvidenceUse]
    evidence_status: dict[str, dict[str, str]]
    uncertainty: Literal["unverified"] = "unverified"


AtMostTwenty = Annotated[list[Nonblank], Field(max_length=20)]


class SynthesisChoice(AgentOutput):
    hypothesis_id: Nonblank
    finding_ids: AtMostTwenty = Field(default_factory=list)
    contradictory_finding_ids: AtMostTwenty = Field(default_factory=list)
    missing_ids: AtMostTwenty = Field(default_factory=list)
    evidence: list[EvidenceUse] = Field(default_factory=list, max_length=20)


class SynthesisDraft(AgentOutput):
    hypotheses: list[SynthesisChoice] = Field(max_length=20)
    priority_missing_ids: AtMostTwenty = Field(default_factory=list)


class Reconsideration(AgentOutput):
    issue_id: Nonblank
    specialist: Nonblank
    position: Literal["retain", "withdraw", "uncertain"]
    focus_ids: AtMostTwenty = Field(default_factory=list)
    withdraw_ids: AtMostTwenty = Field(default_factory=list)


class DebateTurn(AgentOutput):
    round: int
    specialist: Nonblank
    status: Literal["success", "failed", "skipped"]
    reason: str | None = None
    revision: Reconsideration | None = None


class ConsensusOutput(AgentOutput):
    case_id: str | None = None
    status: Literal["skipped", "passthrough", "complete", "fallback"]
    mode: Mode
    method: Literal["none", "single_specialist", "deterministic", "llm"]
    reason: str
    partial: bool
    case_summary: str | None = None
    successful_specialists: list[Nonblank] = Field(default_factory=list)
    unavailable_specialists: dict[str, str] = Field(default_factory=dict)
    evidence_status: dict[str, dict[str, str]] = Field(default_factory=dict)
    reported_risks: dict[str, str] = Field(default_factory=dict)
    highest_reported_risk: str | None = None
    high_risk_specialists: list[Nonblank] = Field(default_factory=list)
    safety_concerns: dict[str, Nonblank] = Field(default_factory=dict)
    items: list[Item] = Field(default_factory=list)
    hypothesis_context: list[HypothesisContext] = Field(default_factory=list)
    agreement_ids: list[Nonblank] = Field(default_factory=list)
    complementary_ids: list[Nonblank] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    unresolved_issue_ids: list[Nonblank] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    synthesis: SynthesisDraft | None = None
    debate_status: Literal["skipped", "complete", "partial"] = "skipped"
    debate_reason: str = "not_requested"
    debate_issue_id: str | None = None
    debate: list[DebateTurn] = Field(default_factory=list)
    limitations: list[Nonblank] = Field(default_factory=list)
    clinical_review_required: Literal[True] = True
