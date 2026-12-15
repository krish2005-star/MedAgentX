"""Typed Critic contracts. Source statements and edit operations stay separate."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from pydantic import Field

from app.consensus.schemas import ConsensusInput, ConsensusOutput, Issue
from app.schemas import AgentOutput, Nonblank

Mode = Literal["disabled", "deterministic", "cove", "refine"]
MODES = ("disabled", "deterministic", "cove", "refine")
Verdict = Literal["supported", "partially_supported", "contradicted", "insufficient",
                  "unverifiable", "not_applicable"]
Action = Literal["retain", "qualify", "flag", "withdraw", "request_information", "clinical_review"]
Kind = Literal["case_report", "case_observation", "specialist_finding", "hypothesis",
               "medical_interpretation", "graph_relationship", "risk", "safety_concern",
               "missing_information", "further_assessment", "uncertainty"]

SEMANTIC_KINDS = {"hypothesis", "specialist_finding", "medical_interpretation",
                  "graph_relationship", "risk", "safety_concern"}


@dataclass(frozen=True)
class CriticConfig:
    mode: Mode = "disabled"
    max_claims: int = 6
    max_questions: int = 6
    retrieve_extra: bool = False
    max_retrieval_operations: int = 4
    max_provider_attempts: int = 4
    attempts_per_stage: int = 1
    max_iterations: int = 1
    context_bytes: int = 24_576
    timeout_seconds: float = 45

    def __post_init__(self):
        limits = ((self.max_claims, 1, 16), (self.max_questions, 1, 16),
                  (self.max_retrieval_operations, 0, 24), (self.max_provider_attempts, 0, 18),
                  (self.attempts_per_stage, 1, 3), (self.max_iterations, 0, 2),
                  (self.context_bytes, 256, 65_536))
        if self.mode not in MODES or type(self.retrieve_extra) is not bool or any(
            type(value) is not int or not lower <= value <= upper for value, lower, upper in limits
        ):
            raise ValueError("Invalid Critic mode or limit.")
        if not isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 180:
            raise ValueError("Invalid Critic timeout.")


class CriticInput(AgentOutput):
    upstream: ConsensusInput
    consensus: ConsensusOutput


class Claim(AgentOutput):
    id: Nonblank
    kind: Kind
    text: Nonblank
    item_id: str | None = None
    specialists: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    contradictory_ids: list[str] = Field(default_factory=list)
    missing_ids: list[str] = Field(default_factory=list)
    issue_ids: list[str] = Field(default_factory=list)
    protected: bool = False
    atomicity: Literal["source_statement", "unsegmented"] = "unsegmented"


class StructuralFinding(AgentOutput):
    code: str
    reference_id: str | None = None
    level: Literal["invalid", "conflict", "gap"]


class Question(AgentOutput):
    id: str
    claim_id: str
    question: str
    specialist: str
    evidence_ids: list[str] = Field(default_factory=list)


class VerificationEvidence(AgentOutput):
    evidence_id: str
    modality: Literal["text", "graph"]
    source: dict
    excerpt: str | None = None
    question_ids: list[str] = Field(default_factory=list)


class Answer(AgentOutput):
    question_id: Nonblank
    summary: Nonblank = Field(max_length=900)
    evidence_ids: list[Nonblank] = Field(default_factory=list, max_length=16)
    case_statement_ids: list[Nonblank] = Field(default_factory=list, max_length=16)


class AnswerBatch(AgentOutput):
    answers: list[Answer] = Field(max_length=16)


class SemanticFinding(AgentOutput):
    claim_id: Nonblank
    verdict: Verdict
    supporting_evidence_ids: list[Nonblank] = Field(default_factory=list, max_length=16)
    contradictory_evidence_ids: list[Nonblank] = Field(default_factory=list, max_length=16)
    case_statement_ids: list[Nonblank] = Field(default_factory=list, max_length=16)
    rationale: Nonblank = Field(max_length=650)
    limitations: list[Nonblank] = Field(default_factory=list, max_length=5)
    action: Action
    method: Literal["model_comparison"] = "model_comparison"


class Comparison(AgentOutput):
    findings: list[SemanticFinding] = Field(max_length=16)


class ReviewedFinding(SemanticFinding):
    evidence_scope: Literal["case_record", "text", "graph_association", "mixed", "no_cited_basis"]


class Operation(AgentOutput):
    claim_id: Nonblank
    action: Action


class EditBatch(AgentOutput):
    operations: list[Operation] = Field(max_length=16)


class Recheck(AgentOutput):
    accepted_claim_ids: list[Nonblank] = Field(max_length=16)


class ReviewedEdit(AgentOutput):
    operation: Operation
    reason: str
    reverification: Literal["reverified", "not_reverified"] = "not_reverified"


class Preservation(AgentOutput):
    high_risk_concerns: dict[str, str] = Field(default_factory=dict)
    minority_item_ids: list[str] = Field(default_factory=list)
    minority_hypotheses: dict[str, str] = Field(default_factory=dict)
    missing_item_ids: list[str] = Field(default_factory=list)
    missing_information: dict[str, str] = Field(default_factory=dict)
    unresolved_issue_ids: list[str] = Field(default_factory=list)
    open_issues: list[Issue] = Field(default_factory=list)
    unavailable_specialists: dict[str, str] = Field(default_factory=dict)
    evidence_status: dict[str, dict[str, str]] = Field(default_factory=dict)


class ReviewedConsensus(AgentOutput):
    original_consensus_ref: str
    edits: list[ReviewedEdit]
    preservation: Preservation


class CriticOutput(AgentOutput):
    case_id: str | None = None
    mode: Mode
    status: Literal["skipped", "complete", "partial", "fallback"]
    termination: str
    original_consensus_ref: str | None = None
    claims: list[Claim] = Field(default_factory=list)
    selected_claim_ids: list[str] = Field(default_factory=list)
    unchecked_claim_ids: list[str] = Field(default_factory=list)
    structural_findings: list[StructuralFinding] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    answers: list[Answer] = Field(default_factory=list)
    findings: list[ReviewedFinding] = Field(default_factory=list)
    verification_evidence: list[VerificationEvidence] = Field(default_factory=list)
    preservation: Preservation = Field(default_factory=Preservation)
    reviewed_consensus: ReviewedConsensus | None = None
    refinement_validation: Literal["not_run", "accepted", "rejected"] = "not_run"
    verification_termination: str | None = None
    iterations: int = 0
    partial: bool = False
    limitations: list[str] = Field(default_factory=list)
    clinical_review_required: Literal[True] = True
