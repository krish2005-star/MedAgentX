"""Versioned report contract shared by JSON, Markdown and future clients."""

from collections import Counter
from hashlib import sha256
import json
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from app.consensus.schemas import DebateTurn, Issue, Item, SynthesisDraft
from app.consensus.schemas import Mode as ConsensusMode
from app.critic.schemas import SEMANTIC_KINDS, Claim, Question, ReviewedEdit, ReviewedFinding, StructuralFinding
from app.critic.schemas import Mode as CriticMode
from app.registry import SPECIALIST_REGISTRY
from app.schemas import AgentOutput, EvidenceSpecialistOutput, Nonblank, PlannerOutput

CLINICAL_NOTICE = "Research decision support. Qualified clinical review is required before any clinical use."
AssemblyStatus = Literal["complete", "partial", "degraded", "failed_upstream", "validation_failed"]
ReportSource = Literal["reviewed_consensus", "consensus", "specialists", "single_specialist", "execution_only"]
EvidenceStatus = Literal["available", "insufficient", "unavailable", "disabled", "not_run"]
StageStatus = Literal["success", "failed", "skipped", "not_run"]
ConsensusStatus = Literal["complete", "passthrough", "fallback", "skipped", "disabled", "unavailable"]
CriticStatus = Literal["complete", "partial", "fallback", "skipped", "disabled", "unavailable", "invalid"]


class CaseOverview(AgentOutput):
    case_id: str | None
    original_text: str | None
    planner_summary: str | None
    source_statement_ids: list[str] = Field(default_factory=list)


class Execution(AgentOutput):
    workflow_status: Literal["complete", "partial", "failed"]
    planner_status: StageStatus
    planner_reason: str | None
    consensus_mode: ConsensusMode
    consensus_status: ConsensusStatus
    critic_mode: CriticMode
    critic_status: CriticStatus
    failure_codes: list[str]


class Participation(AgentOutput):
    specialist: str
    status: StageStatus
    reason: str | None = None
    selected: bool
    assigned_tasks: list[str] = Field(default_factory=list)
    evidence_status: dict[str, EvidenceStatus]
    original_assessment: EvidenceSpecialistOutput | None = None


class ConsensusView(AgentOutput):
    mode: ConsensusMode
    status: ConsensusStatus
    method: Literal["none", "single_specialist", "deterministic", "llm"]
    reason: str
    specialists: list[str]
    agreement_ids: list[str]
    complementary_ids: list[str]
    debate_status: Literal["complete", "partial", "skipped"]
    debate_reason: str
    debate_issue_id: str | None
    debate_rounds: int
    debate: list[DebateTurn]
    synthesis: SynthesisDraft | None


class ClaimView(AgentOutput):
    original: Claim
    supporting_finding_ids: list[str] = Field(default_factory=list)
    case_statement_ids: list[str] = Field(default_factory=list)
    semantic_status: Literal["unchecked", "provisional"] = "unchecked"
    finding: ReviewedFinding | None = None
    edit: ReviewedEdit | None = None
    active: bool = True


class EvidenceOrigin(AgentOutput):
    stage: Literal["retrieval", "specialist", "verification"]
    specialist: str
    question_id: str | None = None
    retrieved_for_verification: bool = False


class EvidenceView(AgentOutput):
    evidence_id: str
    modality: Literal["text", "graph"]
    source: dict
    excerpt: str | None = None
    origins: list[EvidenceOrigin]
    specialist_claim_ids: list[str] = Field(default_factory=list)
    supporting_claim_ids: list[str] = Field(default_factory=list)
    opposing_claim_ids: list[str] = Field(default_factory=list)


class Coverage(AgentOutput):
    total: int = 0
    eligible: int = 0
    selected: int = 0
    checked: int = 0
    unchecked: int = 0
    selection_fraction_of_eligible: float | None = None
    checked_fraction_of_eligible: float | None = None
    checked_fraction_of_selected: float | None = None
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    dispositions: int = 0
    reverified: int = 0
    not_reverified: int = 0


class CriticView(AgentOutput):
    termination: str | None
    verification_termination: str | None
    structural_status: Literal["not_run", "passed", "failed"]
    structural_findings: list[StructuralFinding]
    semantic_performed: bool
    partial: bool
    refinement_validation: Literal["not_run", "accepted", "rejected"]
    refinement_iterations: int
    original_consensus_ref: str | None
    questions: list[Question] = Field(default_factory=list)
    selected_claim_ids: list[str] = Field(default_factory=list)
    unchecked_claim_ids: list[str] = Field(default_factory=list)
    coverage: Coverage = Field(default_factory=Coverage)


class Safety(AgentOutput):
    reported_risks: dict[str, str] = Field(default_factory=dict)
    highest_reported_concern: str | None = None
    high_risk_concerns: dict[str, str] = Field(default_factory=dict)
    minority_item_ids: list[str] = Field(default_factory=list)
    unresolved_issue_ids: list[str] = Field(default_factory=list)


class Reproducibility(AgentOutput):
    upstream_run_id: str | None
    upstream_mode: Literal["mocked", "gemini", "local"]
    report_latency_seconds: float = Field(ge=0)
    configuration: Literal["deterministic"] = "deterministic"
    added_provider_attempts: Literal[0] = 0
    model_settings: dict = Field(default_factory=dict)
    enabled_modalities: list[Literal["text", "graph"]] = Field(default_factory=list)
    artifacts: dict = Field(default_factory=dict)
    fingerprints: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)


def _ensure(condition, message):
    if not condition:
        raise ValueError(message)


class ClinicalReport(AgentOutput):
    schema_version: Literal["1.0"]
    report_id: Nonblank
    status: AssemblyStatus
    validation_status: Literal["passed", "failed"]
    validation_errors: list[str]
    source: ReportSource
    source_reason: str
    case: CaseOverview
    execution: Execution
    planner: PlannerOutput | None
    specialists: list[Participation]
    consensus: ConsensusView | None
    items: dict[str, Item]
    claims: dict[str, ClaimView]
    hypothesis_ids: list[str]
    hypothesis_order: Literal["upstream_priority", "deterministic"]
    issues: dict[str, Issue]
    safety: Safety
    critic: CriticView
    evidence: dict[str, EvidenceView]
    limitations: list[str]
    clinical_review_required: Literal[True] = True
    clinical_review_notice: Literal[CLINICAL_NOTICE] = CLINICAL_NOTICE
    reproducibility: Reproducibility
    content_sha256: str | None = Field(pattern=r"^[a-f0-9]{64}$")

    def canonical_digest(self):
        data = self.model_dump(mode="json", exclude={"report_id": True, "content_sha256": True,
                               "reproducibility": {"upstream_run_id", "report_latency_seconds"}})
        return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @model_validator(mode="after")
    def validate_links(self):
        roles = {entry.specialist: entry for entry in self.specialists}
        _ensure(len(roles) == len(self.specialists) and roles.keys() == SPECIALIST_REGISTRY.keys(),
                "Invalid specialist registry.")
        successful = {role for role, entry in roles.items() if entry.original_assessment is not None}
        selected = set(self.planner.selected_specialists) if self.planner else set()
        _ensure(self.case.planner_summary == (self.planner.case_summary if self.planner else None)
                and {role for role, entry in roles.items() if entry.selected} == selected
                and all(entry.assigned_tasks == (self.planner.tasks_for(role) if role in selected else [])
                        and entry.evidence_status.keys() == {"text", "graph"} for role, entry in roles.items()),
                "Invalid planner or participant trace.")
        for role, entry in roles.items():
            if entry.original_assessment is not None:
                _ensure(entry.original_assessment.specialist == role and entry.selected and entry.status == "success",
                        "Invalid original specialist assessment.")
        risks = {role: roles[role].original_assessment.risk_level for role in successful}
        ranking = ("HIGH", "MODERATE", "LOW", "UNCERTAIN")
        highest = next((risk for risk in ranking if risk in risks.values()), None)
        _ensure(self.safety.reported_risks == risks and self.safety.highest_reported_concern == highest
                and self.safety.high_risk_concerns == {role: roles[role].original_assessment.assessment
                                                        for role, risk in risks.items() if risk == "HIGH"},
                "Invalid safety attribution.")
        _ensure((self.source == "execution_only") == (self.status in ("validation_failed", "failed_upstream"))
                and (self.source == "single_specialist") == (len(successful) == 1)
                and (self.source != "execution_only" or not (self.items or self.issues or successful)
                     and all(not (item.specialist_claim_ids or item.supporting_claim_ids or item.opposing_claim_ids)
                             for item in self.evidence.values())),
                "Invalid selected report source.")
        if self.consensus:
            summary = self.consensus
            _ensure(set(summary.specialists) == successful and
                    set(summary.agreement_ids + summary.complementary_ids) <= self.items.keys()
                    and (summary.debate_issue_id is None or summary.debate_issue_id in self.issues)
                    and summary.debate_rounds == max((turn.round for turn in summary.debate), default=0)
                    and all(turn.specialist in successful and (
                        turn.revision is None or (turn.revision.specialist == turn.specialist
                                                  and turn.revision.issue_id == summary.debate_issue_id
                                                  and set(turn.revision.focus_ids + turn.revision.withdraw_ids) <= self.items.keys())
                    ) for turn in summary.debate), "Invalid consensus or debate trace.")
            if summary.synthesis:
                _ensure(summary.method == "llm"
                        and set(summary.synthesis.priority_missing_ids) <= self.items.keys()
                        and all(choice.hypothesis_id in self.items
                                and self.items[choice.hypothesis_id].kind == "hypothesis"
                                and set(choice.finding_ids + choice.contradictory_finding_ids
                                        + choice.missing_ids) <= self.items.keys()
                                and all(ref.evidence_id in self.evidence and ref.specialist in successful
                                        for ref in choice.evidence) for choice in summary.synthesis.hypotheses),
                        "Invalid synthesis references.")
        _ensure(self.hypothesis_order != "upstream_priority" or self.consensus is not None
                and self.consensus.synthesis is not None, "Missing upstream prioritization.")
        _ensure(self.source not in ("consensus", "reviewed_consensus") or self.consensus is not None,
                "Consensus source lacks an original consensus.")
        _ensure(set(self.safety.minority_item_ids) <= self.items.keys()
                and set(self.safety.unresolved_issue_ids) <= self.issues.keys(), "Invalid safety trace.")
        _ensure(all(key == item.id and all(part.specialist in successful and
                    all(ref.specialist == part.specialist and ref.evidence_id in self.evidence and
                        any(origin.stage == "specialist" and origin.specialist == part.specialist
                            for origin in self.evidence[ref.evidence_id].origins) for ref in part.evidence)
                    for part in item.contributions) for key, item in self.items.items()), "Invalid item trace.")
        _ensure(all(key == issue.id and set(issue.item_ids) <= self.items.keys()
                    and set(issue.specialists) <= roles.keys() for key, issue in self.issues.items()),
                "Invalid issue trace.")

        questions = {question.id: question for question in self.critic.questions}
        by_claim = {question.claim_id: question for question in self.critic.questions}
        _ensure(len(questions) == len(by_claim) == len(self.critic.questions)
                and all(question.claim_id in self.claims and question.specialist in successful
                        and set(question.evidence_ids) <= self.evidence.keys() for question in questions.values()),
                "Invalid verification question trace.")
        for identifier, entry in self.claims.items():
            claim = entry.original
            _ensure(identifier == claim.id and set(claim.specialists) <= roles.keys()
                    and (claim.item_id is None or claim.item_id in self.items)
                    and set(claim.evidence_ids) <= self.evidence.keys()
                    and set(entry.case_statement_ids) <= set(self.case.source_statement_ids)
                    and set(claim.issue_ids) <= self.issues.keys()
                    and set(claim.contradictory_ids + claim.missing_ids + entry.supporting_finding_ids) <= self.items.keys(),
                    "Invalid claim trace.")
            if entry.finding:
                finding = entry.finding
                question = by_claim.get(identifier)
                _ensure(finding.claim_id == identifier and entry.semantic_status == "provisional"
                        and question is not None
                        and set(finding.supporting_evidence_ids + finding.contradictory_evidence_ids) <= set(question.evidence_ids)
                        and set(finding.case_statement_ids) <= set(self.case.source_statement_ids),
                        "Invalid semantic finding trace.")
            else:
                _ensure(entry.semantic_status == "unchecked", "Unchecked claim marked verified.")
            if entry.edit:
                _ensure(entry.edit.operation.claim_id == identifier and entry.finding is not None
                        and self.critic.refinement_validation == "accepted", "Invalid refinement trace.")
            withdrawn = entry.edit is not None and entry.edit.operation.action == "withdraw"
            _ensure(entry.active != withdrawn and not (claim.protected and withdrawn), "Invalid claim disposition.")
        excerpts = {key for key, entry in self.claims.items()
                    if entry.original.kind in ("case_report", "case_observation")}
        _ensure(excerpts == set(self.case.source_statement_ids) and all(
            self.claims[key].original.text in (self.case.original_text or "") for key in excerpts
        ), "Invalid case excerpt trace.")
        _ensure(len(self.hypothesis_ids) == len(set(self.hypothesis_ids))
                and set(self.hypothesis_ids) == {key for key, entry in self.claims.items()
                                                if entry.original.kind == "hypothesis" and entry.active},
                "Invalid active hypotheses.")
        self._validate_evidence(roles, questions)
        self._validate_coverage()
        _ensure((self.validation_status == "failed") == (self.status == "validation_failed")
                and bool(self.validation_errors) == (self.status == "validation_failed"), "Invalid assembly status.")
        digest = self.canonical_digest()
        _ensure(self.content_sha256 in (None, digest), "Report content hash mismatch.")
        self.content_sha256 = digest
        return self

    def _validate_evidence(self, roles, questions):
        for key, ref in self.evidence.items():
            _ensure(key == ref.evidence_id and key.startswith("ev-" if ref.modality == "text" else "kg-")
                    and bool(ref.origins), "Invalid evidence identity.")
            for origin in ref.origins:
                _ensure(origin.specialist in roles, "Invalid evidence owner.")
                if origin.stage == "verification":
                    question = questions.get(origin.question_id)
                    _ensure(question is not None and key in question.evidence_ids
                            and question.specialist == origin.specialist, "Invalid verification evidence scope.")
                else:
                    _ensure(origin.question_id is None, "Invalid specialist evidence scope.")
            _ensure(set(ref.specialist_claim_ids) == {identifier for identifier, entry in self.claims.items()
                                                     if key in entry.original.evidence_ids}
                    and set(ref.supporting_claim_ids) == {identifier for identifier, entry in self.claims.items()
                                                         if entry.finding and key in entry.finding.supporting_evidence_ids}
                    and set(ref.opposing_claim_ids) == {identifier for identifier, entry in self.claims.items()
                                                       if entry.finding and key in entry.finding.contradictory_evidence_ids},
                    "Invalid evidence backlink.")

    def _validate_coverage(self):
        selected = self.critic.selected_claim_ids
        unchecked = self.critic.unchecked_claim_ids
        checked = {key for key, entry in self.claims.items() if entry.finding}
        coverage = self.critic.coverage
        if self.execution.critic_status in ("disabled", "skipped", "invalid", "unavailable"):
            _ensure(not (selected or unchecked or checked or self.critic.questions
                         or self.critic.semantic_performed or self.critic.structural_findings)
                    and self.critic.structural_status == "not_run"
                    and self.critic.refinement_validation == "not_run"
                    and coverage == Coverage(), "Unavailable Critic has verification results.")
            return
        eligible = {key for key, entry in self.claims.items() if entry.original.kind in SEMANTIC_KINDS}
        edits = [entry.edit for entry in self.claims.values() if entry.edit]
        verdicts = Counter(entry.finding.verdict for entry in self.claims.values() if entry.finding)
        reverified = sum(edit.reverification == "reverified" for edit in edits)
        _ensure(len(selected) == len(set(selected)) and set(selected) <= eligible
                and set(selected) == {question.claim_id for question in self.critic.questions}
                and len(unchecked) == len(set(unchecked))
                and coverage.eligible == len(eligible)
                and coverage.selection_fraction_of_eligible == (len(selected) / len(eligible) if eligible else None)
                and coverage.checked_fraction_of_eligible == (len(checked) / len(eligible) if eligible else None)
                and coverage.checked_fraction_of_selected == (len(checked) / len(selected) if selected else None)
                and coverage.verdict_counts == verdicts and coverage.dispositions == len(edits)
                and coverage.reverified == reverified and coverage.not_reverified == len(edits) - reverified
                and set(unchecked) == self.claims.keys() - checked and checked <= set(selected)
                and coverage.total == len(self.claims) and coverage.selected == len(selected)
                and coverage.checked == len(checked) and coverage.unchecked == len(unchecked)
                and self.critic.semantic_performed == bool(checked), "Invalid verification coverage.")
