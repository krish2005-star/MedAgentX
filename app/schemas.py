from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, field_validator, model_validator

from .registry import SPECIALIST_REGISTRY, canonical_specialist

Nonblank = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]

# Passed explicitly by the separately authorized D-CUSTOM demonstration. The
# default contract remains unchanged for research runs and fixed D1–D4 demos.
DEFAULT_SPECIALIST_RESPONSE_CONTRACT = "specialist-v1"
LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT = "local-evidence-differential-v1"
LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT = "local-structured-differential-v2"


class AgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always", hide_input_in_errors=True)


class SpecialistTasks(AgentOutput):
    specialist: Nonblank
    tasks: list[Nonblank] = Field(min_length=1)

    _canonicalize = field_validator("specialist")(canonical_specialist)


class PlannerOutput(AgentOutput):
    case_summary: Nonblank
    complexity: Literal["LOW", "MEDIUM", "HIGH"]
    selected_specialists: list[Nonblank] = Field(min_length=1, max_length=len(SPECIALIST_REGISTRY))
    reasoning_tasks: list[Nonblank] = Field(default_factory=list)
    routing_rationale: Nonblank
    requires_multi_specialist: StrictBool
    specialist_tasks: list[SpecialistTasks] | None = None

    @field_validator("selected_specialists")
    @classmethod
    def validate_specialists(cls, specialists: list[str]) -> list[str]:
        canonical = [canonical_specialist(name) for name in specialists]
        if len(set(canonical)) != len(canonical):
            raise ValueError("Selected specialists must be unique.")
        return canonical

    @model_validator(mode="after")
    def validate_route(self):
        count = len(self.selected_specialists)
        limit = {"LOW": 1, "MEDIUM": 2, "HIGH": len(SPECIALIST_REGISTRY)}[self.complexity]
        if count > limit:
            raise ValueError("Specialist count is inconsistent with case complexity.")
        if self.requires_multi_specialist != (count > 1):
            raise ValueError("The multi-specialist flag must match the specialist count.")
        if self.specialist_tasks is None:
            if not self.reasoning_tasks:
                raise ValueError("Legacy plans must contain reasoning tasks.")
            return self

        assigned = {assignment.specialist: assignment.tasks for assignment in self.specialist_tasks}
        if len(assigned) != len(self.specialist_tasks) or set(assigned) != set(self.selected_specialists):
            raise ValueError("Match one task assignment to each selected specialist.")
        self.reasoning_tasks = [
            task for specialist in self.selected_specialists for task in assigned[specialist]
        ]
        return self

    def tasks_for(self, specialist: str) -> list[str]:
        if self.specialist_tasks is None:
            return self.reasoning_tasks
        return next(assignment.tasks for assignment in self.specialist_tasks if assignment.specialist == specialist)


class RoutedPlannerOutput(PlannerOutput):
    specialist_tasks: list[SpecialistTasks]


class SpecialistOutput(AgentOutput):
    specialist: Nonblank
    assessment: Nonblank
    possible_conditions: list[Nonblank] = Field(default_factory=list)
    supporting_findings: list[Nonblank] = Field(default_factory=list)
    missing_information: list[Nonblank] = Field(default_factory=list)
    risk_level: Literal["LOW", "MODERATE", "HIGH", "UNCERTAIN"]
    rationale: Nonblank
    limitations: list[Nonblank] = Field(default_factory=list)

    _canonicalize = field_validator("specialist")(canonical_specialist)


class EvidenceClaim(AgentOutput):
    statement: Nonblank
    evidence_ids: list[Nonblank] = Field(min_length=1)


class EvidenceSpecialistOutput(SpecialistOutput):
    evidence_supported_conditions: list[EvidenceClaim] = Field(default_factory=list)
    evidence_supported_findings: list[EvidenceClaim] = Field(default_factory=list)

    def cited_evidence_ids(self) -> set[str]:
        claims = self.evidence_supported_conditions + self.evidence_supported_findings
        return {identifier for claim in claims for identifier in claim.evidence_ids}


class LocalEvidenceSpecialistOutput(EvidenceSpecialistOutput):
    """Require an explicit structured differential decision for the local candidate."""

    differential_status: Literal["evidence_supported", "tentative", "insufficient"]
    possible_conditions: list[Nonblank] = Field(max_length=4)
    supporting_findings: list[Nonblank] = Field(max_length=6)
    missing_information: list[Nonblank] = Field(max_length=6)

    @model_validator(mode="after")
    def check_differential(self):
        if self.differential_status == "insufficient":
            if self.possible_conditions or self.evidence_supported_conditions or not self.missing_information:
                raise ValueError("Abstention requires information gaps without proposed conditions.")
        elif not self.possible_conditions:
            raise ValueError("A differential requires structured possibilities.")
        if any(claim.statement not in self.possible_conditions for claim in self.evidence_supported_conditions):
            raise ValueError("A cited possibility must match a structured differential entry.")
        if self.differential_status == "evidence_supported" and not self.evidence_supported_conditions:
            raise ValueError("An evidence-supported differential requires cited support.")
        return self


ConditionIdentifier = Annotated[str, StringConstraints(pattern=r"^c[1-4]$")]
ScopedEvidenceIdentifier = Annotated[str, StringConstraints(pattern=r"^(ev|kg)-[a-f0-9]{24}$")]


class LocalConditionProposal(AgentOutput):
    """One canonical model-facing representation for a proposed condition."""

    condition_id: ConditionIdentifier
    name: Annotated[str, StringConstraints(min_length=1, max_length=180, strip_whitespace=True)]
    reasoning: Annotated[str, StringConstraints(min_length=1, max_length=360, strip_whitespace=True)]
    support_status: Literal["evidence_supported", "tentative"]
    evidence_ids: list[ScopedEvidenceIdentifier] = Field(max_length=4)

    @model_validator(mode="after")
    def check_support(self):
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("A condition repeats an evidence identifier.")
        if (self.support_status == "evidence_supported") != bool(self.evidence_ids):
            raise ValueError("Condition support status must match its evidence references.")
        return self


class LocalStructuredSpecialistOutput(AgentOutput):
    """Versioned D-CUSTOM wire response, converted to the stable canonical contract."""

    specialist: Nonblank
    assessment: Annotated[str, StringConstraints(min_length=1, max_length=600, strip_whitespace=True)]
    conditions: list[LocalConditionProposal] = Field(max_length=4)
    supporting_findings: list[Annotated[str, StringConstraints(min_length=1, max_length=180,
                                                               strip_whitespace=True)]] = Field(max_length=6)
    evidence_supported_findings: list[EvidenceClaim] = Field(max_length=6)
    missing_information: list[Annotated[str, StringConstraints(min_length=1, max_length=180,
                                                               strip_whitespace=True)]] = Field(max_length=6)
    risk_level: Literal["LOW", "MODERATE", "HIGH", "UNCERTAIN"]
    rationale: Annotated[str, StringConstraints(min_length=1, max_length=500, strip_whitespace=True)]
    limitations: list[Annotated[str, StringConstraints(min_length=1, max_length=180,
                                                       strip_whitespace=True)]] = Field(max_length=6)
    differential_status: Literal["evidence_supported", "tentative", "insufficient"]

    _canonicalize = field_validator("specialist")(canonical_specialist)

    @field_validator("evidence_supported_findings")
    @classmethod
    def validate_finding_claims(cls, claims):
        if any(len(set(claim.evidence_ids)) != len(claim.evidence_ids) for claim in claims):
            raise ValueError("A finding repeats an evidence identifier.")
        return claims

    @model_validator(mode="after")
    def check_differential(self):
        ids = [row.condition_id for row in self.conditions]
        names = [row.name.casefold() for row in self.conditions]
        if len(set(ids)) != len(ids):
            raise ValueError("Condition identifiers must be unique.")
        if len(set(names)) != len(names):
            raise ValueError("The differential repeats a condition.")
        supported = any(row.support_status == "evidence_supported" for row in self.conditions)
        if self.differential_status == "insufficient":
            if self.conditions or not self.missing_information:
                raise ValueError("Abstention requires no conditions and specific information gaps.")
        elif self.differential_status == "evidence_supported":
            if not supported:
                raise ValueError("An evidence-supported differential requires a supported condition.")
        elif not self.conditions or supported:
            raise ValueError("Tentative status requires tentative conditions only.")
        return self

    def canonical(self) -> LocalEvidenceSpecialistOutput:
        condition_rationale = "\n".join(
            f"{row.condition_id} ({row.support_status}): {row.name}. Reasoning: {row.reasoning}"
            for row in self.conditions
        )
        rationale = self.rationale
        if condition_rationale:
            rationale += "\nCondition-specific reasoning:\n" + condition_rationale
        return LocalEvidenceSpecialistOutput(
            specialist=self.specialist,
            assessment=self.assessment,
            possible_conditions=[row.name for row in self.conditions],
            supporting_findings=self.supporting_findings,
            missing_information=self.missing_information,
            risk_level=self.risk_level,
            rationale=rationale,
            limitations=self.limitations,
            differential_status=self.differential_status,
            evidence_supported_conditions=[
                EvidenceClaim(statement=row.name, evidence_ids=row.evidence_ids)
                for row in self.conditions if row.support_status == "evidence_supported"
            ],
            evidence_supported_findings=self.evidence_supported_findings,
        )
