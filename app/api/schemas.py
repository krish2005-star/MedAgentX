"""Versioned HTTP request and response contracts."""

from datetime import datetime
from typing import Annotated, Literal, get_args
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictStr, StringConstraints

from app.consensus.schemas import Mode as ConsensusMode
from app.critic.schemas import Mode as CriticMode
from app.report.schemas import AssemblyStatus, StageStatus

API_VERSION = "1"
REPORT_VERSION = "1.0"
RetrievalMode = Literal["none", "text", "graph", "combined"]
RETRIEVAL_MODES = get_args(RetrievalMode)
ExecutionMode = Literal["mock", "live"]
RunExecutionMode = Literal["mock", "live", "local"]
Profile = Literal["basic", "evidence-grounded", "advanced-research"]
CaseId = Annotated[StrictStr, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
RunState = Literal["queued", "running", "completed", "failed"]
WorkflowState = Literal["complete", "partial", "failed"]
ArtifactStatus = Literal["available", "unavailable"]
MAX_CASE_CHARS = 16_384


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class RunRequest(Contract):
    execution_mode: ExecutionMode = "mock"
    sample_case_id: CaseId | None = None
    patient_case: Annotated[StrictStr, StringConstraints(min_length=1, max_length=MAX_CASE_CHARS)] | None = None
    case_id: CaseId | None = None
    profile: Profile | None = None
    retrieval: RetrievalMode | None = None
    consensus: ConsensusMode | None = None
    critic: CriticMode | None = None


class WorkflowOptions(Contract):
    profile: Profile | None = None
    retrieval: RetrievalMode = "none"
    consensus: ConsensusMode = "disabled"
    critic: CriticMode = "disabled"


PROFILES = {
    "basic": WorkflowOptions(profile="basic"),
    "evidence-grounded": WorkflowOptions(profile="evidence-grounded", retrieval="combined",
                                          consensus="deterministic", critic="deterministic"),
    "advanced-research": WorkflowOptions(profile="advanced-research", retrieval="combined",
                                         consensus="adaptive", critic="refine"),
}


class Limits(Contract):
    max_concurrent_runs: int
    max_queued_runs: int
    max_retained_runs: int
    retention_seconds: float
    max_body_bytes: int
    max_case_chars: int
    max_model_attempts: int
    body_timeout_seconds: float


class Capacity(Contract):
    running: int
    queued: int
    retained: int


class ArtifactAvailability(Contract):
    text: ArtifactStatus
    graph: ArtifactStatus


class Liveness(Contract):
    status: Literal["alive"] = "alive"


class Readiness(Contract):
    ready: bool
    api_configuration: Literal["valid", "invalid"]
    workflow: Literal["available", "unavailable"]
    dependencies: Literal["available", "unavailable"]
    text_dependency: ArtifactStatus
    mock: Literal["ready", "unavailable"]
    live: Literal["disabled", "configured", "misconfigured"]
    artifacts: ArtifactAvailability


class Specialist(Contract):
    id: str
    display_name: str
    description: str


class SampleCase(Contract):
    id: CaseId
    type: str
    patient_case: str
    synthetic: Literal[True] = True


class ProfileCapability(WorkflowOptions):
    execution_modes: list[ExecutionMode]


class Capabilities(Contract):
    local_patient_available: bool = False
    patient_demo_available: bool = False
    api_version: str = API_VERSION
    report_schema_version: str = REPORT_VERSION
    execution_modes: list[ExecutionMode]
    retrieval_modes: list[RetrievalMode]
    consensus_modes: list[ConsensusMode]
    critic_modes: list[CriticMode]
    profiles: list[ProfileCapability]
    critic_requires_consensus: Literal[True] = True
    mock_requires_synthetic_case: Literal[True] = True
    specialists: list[Specialist]
    report_formats: list[Literal["json", "markdown"]] = Field(default_factory=lambda: ["json", "markdown"])
    artifacts: ArtifactAvailability
    limits: Limits


class StageSummary(Contract):
    status: StageStatus
    reason: str | None
    attempt_count: int
    retry_count: int


class TokenUsage(Contract):
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None


class WorkflowSummary(Contract):
    upstream_run_id: UUID
    status: WorkflowState
    model_attempt_count: int
    retry_count: int
    usage: TokenUsage
    usage_coverage: TokenUsage
    latency_seconds: float
    report_latency_seconds: float
    stages: dict[str, StageSummary]


class RunStatus(Contract):
    api_version: str = API_VERSION
    run_id: UUID
    execution_mode: RunExecutionMode
    configuration: WorkflowOptions
    state: RunState
    submitted_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    expires_at: datetime | None = None
    queue_wait_seconds: float | None = None
    worker_duration_seconds: float | None = None
    estimated_max_model_attempts: int
    report_available: bool = False
    report_status: AssemblyStatus | None = None
    workflow: WorkflowSummary | None = None
    error_code: str | None = None


class ValidationDetail(Contract):
    location: list[str | int]
    code: str


class ApiError(Contract):
    code: str
    message: str
    request_id: UUID
    details: list[ValidationDetail] = Field(default_factory=list)
