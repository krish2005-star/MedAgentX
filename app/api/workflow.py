"""Resolve a submitted configuration and invoke the existing report-enabled workflow."""

from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Callable
from uuid import UUID

from app.config import ConfigurationError, Settings, load_settings
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ERROR_MESSAGES
from app.kg.context import GraphConfig
from app.kg.store import GraphError, GraphStore
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig
from app.rag.corpus import RetrievalError, load_corpus
from app.registry import SPECIALIST_REGISTRY
from app.report.demo import SYNTHETIC_ROUTES, demo_graph, synthetic_invoker
from app.report.schemas import ClinicalReport
from app.report.patient import PatientIntake, chest_and_breathing, graph_reference_description
from app.report.patient_demo import LIMITED_NOTICE, PREPARED_NOTICE, REPLAY_NOTICE, match_case, prepared_invoker, replay_case

from .config import ApiSettings
from .errors import ApiProblem
from .schemas import (PROFILES, ArtifactAvailability, Capabilities, ExecutionMode, ProfileCapability, Readiness, RunExecutionMode, RunRequest,
                      SampleCase, Specialist, StageSummary, WorkflowOptions, WorkflowSummary)


@dataclass(frozen=True)
class Submission:
    mode: RunExecutionMode
    options: WorkflowOptions
    estimated_attempts: int
    patient_case: str = field(repr=False)
    case_id: str | None = None
    mock_case_id: str | None = None
    intake: PatientIntake | None = field(default=None, repr=False)
    offline_patient: bool = False
    replay_requested: bool = False


@dataclass(frozen=True)
class WorkflowResult:
    report: ClinicalReport = field(repr=False)
    summary: WorkflowSummary
    patient_notice: str | None = None
    patient_context: tuple[list[str], dict[str, str]] | None = field(default=None, repr=False)


def maximum_attempts(settings: Settings, consensus: ConsensusConfig, critic: CriticConfig) -> int:
    # Allow every canonical role plus the planner, even if actual routing uses fewer roles.
    total = (1 + len(SPECIALIST_REGISTRY)) * settings.max_attempts
    if consensus.mode in ("single", "adaptive"):
        total += consensus.synthesis_attempts
    if consensus.mode == "adaptive":
        total += consensus.max_debate_requests
    if critic.mode in ("cove", "refine"):
        total += critic.max_provider_attempts
    return total


def specialists() -> list[Specialist]:
    return [Specialist(id=role, display_name="General Medicine" if role == "GeneralMedicine" else role,
                       description=description) for role, description in SPECIALIST_REGISTRY.items()]


class WorkflowService:
    def __init__(self, settings: ApiSettings, work: Path, *, config_valid: bool, runner: Callable = run_planner,
                 research_retrieval: RetrievalConfig | None = None, local_patient=None):
        if research_retrieval is not None and research_retrieval.dense is None:
            raise ValueError("Research retrieval requires an explicit dense candidate.")
        self.settings = settings
        self.config_valid = config_valid
        self.runner = runner
        self.research_retrieval = research_retrieval
        self.local_patient = local_patient if config_valid else None
        self.samples = {}
        self.text_path = None
        self.numpy_ready = False
        self.graph_config = None
        self.live_settings = None
        self.mock_settings = Settings(planner_model="gemini-offline-fixture")
        if not config_valid:
            return
        try:
            samples = [SampleCase.model_validate(row) for row in load_sample_cases()]
            # Only scenarios with controlled responses qualify for mock execution.
            self.samples = {sample.id: sample for sample in samples if sample.id in SYNTHETIC_ROUTES}
        except (OSError, TypeError, ValueError):
            pass
        try:
            import_module("numpy")
            self.numpy_ready = True
        except ImportError:
            pass
        try:
            load_corpus(settings.text_corpus_path)
            self.text_path = settings.text_corpus_path
        except RetrievalError:
            pass
        try:
            graph_config = (GraphConfig(settings.graph_artifact_path) if settings.graph_artifact_path is not None
                            else demo_graph(work / "development.sqlite"))
            graph = GraphStore(graph_config.artifact_path)
            graph.close()
            self.graph_config = graph_config
        except (GraphError, OSError, ValueError, KeyError, TypeError):
            pass
        if settings.enable_live or settings.enable_patient_demo:
            try:
                self.live_settings = load_settings()
            except ConfigurationError:
                pass

    def artifacts(self) -> ArtifactAvailability:
        graph_path = self.graph_config.artifact_path if self.graph_config else None
        return ArtifactAvailability(
            text="available" if self.text_path and self.text_path.is_file() else "unavailable",
            graph="available" if graph_path and graph_path.is_file()
            and graph_path.with_suffix(graph_path.suffix + ".sha256").is_file() else "unavailable",
        )

    def readiness(self, accepting: bool) -> Readiness:
        return Readiness(
            ready=self.config_valid and accepting and bool(self.samples or self.live_settings),
            api_configuration="valid" if self.config_valid else "invalid",
            workflow="available" if accepting and self.config_valid else "unavailable",
            dependencies="available",
            text_dependency="available" if self.numpy_ready else "unavailable",
            mock="ready" if self.samples and accepting else "unavailable",
            live="disabled" if not self.settings.enable_live else "configured" if self.live_settings else "misconfigured",
            artifacts=self.artifacts(),
        )

    def _allowed(self, options: WorkflowOptions) -> bool:
        return (options.retrieval in self.settings.allowed_retrieval
                and options.consensus in self.settings.allowed_consensus
                and options.critic in self.settings.allowed_critic)

    def _missing_artifact(self, options: WorkflowOptions, artifacts: ArtifactAvailability) -> str | None:
        if options.retrieval in ("text", "combined"):
            if artifacts.text == "unavailable":
                return "text_artifact_unavailable"
            if options.retrieval == "combined" and not self.numpy_ready:
                return "text_dependency_unavailable"
        if options.retrieval in ("graph", "combined") and artifacts.graph == "unavailable":
            return "graph_artifact_unavailable"
        return None

    def capabilities(self, accepting: bool) -> Capabilities:
        ready = self.readiness(accepting)
        modes = []
        if ready.mock == "ready":
            modes.append("mock")
        if ready.live == "configured" and ready.workflow == "available":
            modes.append("live")
        retrieval = [mode for mode in self.settings.allowed_retrieval
                     if self._missing_artifact(WorkflowOptions(retrieval=mode), ready.artifacts) is None]
        profiles = []
        for options in PROFILES.values():
            if self._allowed(options) and options.retrieval in retrieval:
                supported = [
                    mode for mode in modes if self._estimate(options, mode) <= self.settings.max_model_attempts
                    and (mode != "live" or options.retrieval == "none")
                ]
                if supported:
                    profiles.append(ProfileCapability(**options.model_dump(), execution_modes=supported))
        return Capabilities(
            local_patient_available=self.local_patient_available(),
            patient_demo_available=bool(self.patient_settings()),
            execution_modes=modes, retrieval_modes=retrieval, consensus_modes=list(self.settings.allowed_consensus),
            critic_modes=list(self.settings.allowed_critic), profiles=profiles,
            specialists=specialists(), artifacts=ready.artifacts, limits=self.settings.limits(),
        )

    def local_patient_available(self):
        if self.local_patient is None:
            return False
        try:
            options, estimate = self.local_patient.configuration()
            return self._allowed(options) and estimate <= self.settings.max_model_attempts
        except (OSError, TypeError, ValueError):
            return False

    def prepare_local_patient(self, intake: PatientIntake):
        if not self.local_patient_available():
            raise ApiProblem(503, "local_patient_disabled", "An approved local synthetic assessment is unavailable.")
        case = intake.case_text()
        if len(case) > self.settings.max_case_chars:
            raise ApiProblem(413, "case_too_large", "The case description exceeds the server size limit.")
        try:
            approval = self.local_patient.validate(intake)
            options, estimate = self.local_patient.approved_configuration(approval)
        except (OSError, TypeError, ValueError):
            raise ApiProblem(403, "local_case_not_authorized", "This synthetic case is not authorized.") from None
        if not self._allowed(options) or estimate > self.settings.max_model_attempts:
            raise ApiProblem(503, "local_patient_disabled", "An approved local synthetic assessment is unavailable.")
        return Submission("local", options, estimate, case, intake=intake)

    def patient_settings(self):
        if (not self.settings.enable_patient_demo or self.live_settings is None
                or not self._allowed(PROFILES["advanced-research"])
                or self._missing_artifact(PROFILES["advanced-research"], self.artifacts())):
            return None
        from .patient_live import CEILING, PILOT_MODEL, configured_evidence

        if (self.settings.max_model_attempts < CEILING or self.live_settings.planner_model != PILOT_MODEL
                or self.live_settings.model_for("Cardiology") != PILOT_MODEL or not configured_evidence()):
            return None
        return self.live_settings.model_copy(update={"max_attempts": 1,
                                                     "request_timeout": min(self.live_settings.request_timeout, 60),
                                                     "run_budget": min(self.live_settings.run_budget, 180)})

    def patient_approval(self, case_text):
        from .patient_live import configured_evidence, load_approval

        try:
            directory = configured_evidence()
            if directory is None:
                raise ValueError("Patient evidence policy is unavailable.")
            approval, approval_hash = load_approval(case_text, directory)
            return approval, approval_hash, directory
        except (OSError, ValueError, RuntimeError):
            raise ApiProblem(403, "patient_case_not_authorized",
                             "This synthetic case does not have a current live authorization.") from None

    def prepare_offline_patient(self, intake: PatientIntake, replay: bool):
        text = intake.case_text()
        if len(text) > self.settings.max_case_chars:
            raise ApiProblem(413, "case_too_large", "The case description exceeds the server size limit.")
        case_id = match_case(intake)
        options = PROFILES["advanced-research"]
        if case_id and (not self._allowed(options) or self._missing_artifact(options, self.artifacts())):
            raise ApiProblem(503, "offline_evidence_unavailable", "Required evidence for the prepared case is unavailable.")
        if replay and (case_id not in self.samples or replay_case(case_id, self.samples[case_id].patient_case) is None):
            raise ApiProblem(422, "offline_replay_not_available", "No historical response exactly matches this intake.")
        return Submission("mock", options, 0, text, case_id=case_id, intake=intake,
                          offline_patient=True, replay_requested=replay)

    def prepare_patient(self, intake: PatientIntake):
        if not self.patient_settings():
            raise ApiProblem(503, "patient_demo_disabled", "Custom synthetic assessment is unavailable.")
        from .patient_live import CEILING

        text = intake.case_text()
        if len(text) > self.settings.max_case_chars:
            raise ApiProblem(413, "case_too_large", "The case description exceeds the server size limit.")
        self.patient_approval(text)
        return Submission("live", PROFILES["advanced-research"], CEILING, text, intake=intake)

    def _estimate(self, options: WorkflowOptions, mode: ExecutionMode) -> int:
        settings = self.live_settings if mode == "live" else self.mock_settings
        return maximum_attempts(settings, ConsensusConfig(mode=options.consensus), CriticConfig(mode=options.critic))

    def prepare(self, request: RunRequest) -> Submission:
        if not self.config_valid:
            raise ApiProblem(503, "api_misconfigured", "The API configuration is invalid.")
        if request.execution_mode == "live" and not self.settings.enable_live:
            raise ApiProblem(403, "live_disabled", "Live execution is disabled on this server.")
        settings = self.live_settings if request.execution_mode == "live" else self.mock_settings
        if settings is None:
            raise ApiProblem(503, "live_misconfigured", "Live execution requires valid server configuration.")
        if request.execution_mode == "mock" and not self.samples:
            raise ApiProblem(503, "samples_unavailable", "Synthetic demonstration cases are unavailable.")
        if (request.sample_case_id is None) == (request.patient_case is None):
            raise ApiProblem(422, "invalid_case_selection", "Provide exactly one of sample_case_id and patient_case.")
        if request.profile and any(value is not None for value in (request.retrieval, request.consensus, request.critic)):
            raise ApiProblem(422, "conflicting_configuration", "Choose a profile or individual workflow modes.")
        options = (PROFILES[request.profile] if request.profile else WorkflowOptions(
            retrieval=request.retrieval or "none", consensus=request.consensus or "disabled",
            critic=request.critic or "disabled",
        ))
        if options.critic != "disabled" and options.consensus == "disabled":
            raise ApiProblem(422, "critic_requires_consensus", "Enable consensus to use the Critic.")
        if request.execution_mode == "live" and options.retrieval != "none":
            raise ApiProblem(403, "live_evidence_requires_approval", "Provider evidence is available only for an approved synthetic assessment.")
        if not self._allowed(options):
            raise ApiProblem(422, "configuration_not_allowed", "The selected modes are disabled by server policy.")
        if missing := self._missing_artifact(options, self.artifacts()):
            raise ApiProblem(503, missing, "A required local retrieval resource is unavailable.")
        estimate = self._estimate(options, request.execution_mode)
        if estimate > self.settings.max_model_attempts:
            raise ApiProblem(422, "attempt_budget_exceeded", "The estimated attempt ceiling exceeds server policy.")

        if request.sample_case_id is not None:
            case = self.samples.get(request.sample_case_id)
            if case is None:
                raise ApiProblem(422, "unknown_sample_case", "Select a bundled synthetic case.")
            original = case.patient_case
        else:
            original = request.patient_case
            case = next((sample for sample in self.samples.values() if sample.patient_case == original), None)
        if len(original) > self.settings.max_case_chars:
            raise ApiProblem(413, "case_too_large", "The case description exceeds the server size limit.")
        if not original.strip():
            raise ApiProblem(422, "invalid_case", "The case description must be nonblank.")
        if any((ord(char) < 32 and char not in "\t\r\n") or 0xD800 <= ord(char) <= 0xDFFF for char in original):
            raise ApiProblem(422, "invalid_case", "The case description contains unsupported characters.")
        if request.execution_mode == "mock" and case is None:
            raise ApiProblem(422, "unsupported_mock_case", "Mock execution requires an exact bundled synthetic case.")
        return Submission(request.execution_mode, options, estimate, original,
                          request.case_id or (case.id if case else None), case.id if case else None)

    def execute(self, run_id: UUID, submission: Submission) -> WorkflowResult:
        options = submission.options
        mocked = submission.mode == "mock"
        if submission.mode == "local":
            from app.local_patient import CUSTOM_DEMONSTRATION_NOTICE, CUSTOM_DEMONSTRATION_STAGE, DEMONSTRATION_NOTICE, NOTICE

            if self.local_patient is None or submission.intake is None:
                raise ValueError("Local execution requires a synthetic intake and authorized runner.")
            approval = self.local_patient.validate(submission.intake)
            approved_options, estimate = self.local_patient.approved_configuration(approval)
            if (options != approved_options or submission.estimated_attempts != estimate
                    or not self._allowed(options) or estimate > self.settings.max_model_attempts):
                raise ValueError("Local submission does not match the approved workflow.")
            result = self.local_patient.run(submission.intake, run_id)
            report = ClinicalReport.model_validate(result["report"])
            if (report.execution.consensus_mode != options.consensus or report.execution.critic_mode != options.critic
                    or result["metadata"]["attempt_count"] > estimate):
                raise ValueError("Local execution does not match the approved workflow.")
            notice = (CUSTOM_DEMONSTRATION_NOTICE if approval.get("stage") == CUSTOM_DEMONSTRATION_STAGE
                      else DEMONSTRATION_NOTICE if options.profile == "evidence-grounded" else NOTICE)
            return self._result(run_id, report, result["metadata"], "local", report.case.case_id, notice)
        if submission.intake is not None and not submission.offline_patient:
            from .patient_live import run_approved

            settings = self.patient_settings()
            if settings is None:
                raise ValueError("Synthetic assessment is unavailable.")
            approval, approval_hash, directory = self.patient_approval(submission.patient_case)
            result = run_approved(submission.intake, settings, approval, approval_hash, directory,
                                  execution_id=run_id, runner=self.runner)
            report = ClinicalReport.model_validate(result["report"])
            return self._result(run_id, report, result["metadata"], "gemini", report.case.case_id, None)
        retrieval = None
        if options.retrieval in ("text", "combined"):
            retrieval = RetrievalConfig(
                mode="text" if options.retrieval == "text" else "hybrid",
                corpus_path=self.text_path,
            )
        if (self.research_retrieval is not None and mocked and submission.intake is None
                and options.retrieval == "combined" and options.consensus == "adaptive" and options.critic == "refine"):
            retrieval = self.research_retrieval
        if submission.offline_patient and submission.case_id is None:
            return self._limited_patient(run_id, submission)
        notice = None
        if submission.offline_patient:
            archive = None
            if submission.replay_requested:
                archive = replay_case(submission.case_id, self.samples[submission.case_id].patient_case)
                if archive is None:
                    raise ValueError("The matching historical response is unavailable.")
            notice = REPLAY_NOTICE if archive else PREPARED_NOTICE
            invoker = prepared_invoker(submission.case_id, archive)
        else:
            invoker = synthetic_invoker(submission.mock_case_id) if mocked else None
        guard = nullcontext((invoker, submission.case_id))
        settings = self.mock_settings if mocked else self.live_settings
        if submission.offline_patient:
            model_label = "offline-historical-replay" if submission.replay_requested else "offline-prepared-assessment"
            settings = self.mock_settings.model_copy(update={"planner_model": model_label})
        with guard as (invoker, case_id):
            result = self.runner(
                submission.patient_case, case_id=case_id, execution_id=run_id,
                settings=settings, invoker=invoker, retrieval=retrieval,
                knowledge_graph=self.graph_config if options.retrieval in ("graph", "combined") else None,
                consensus=ConsensusConfig(mode=options.consensus), critic=CriticConfig(mode=options.critic), report=True,
            )
        report = ClinicalReport.model_validate(result["report"])
        metadata = result["metadata"]
        return self._result(run_id, report, metadata, "mocked" if mocked else "gemini", case_id, notice)

    def _limited_patient(self, run_id, submission):
        from app.report.assembly import assemble_report
        from app.state import RunContext, initial_state

        text_config = RetrievalConfig(mode="hybrid", corpus_path=self.text_path, all_specialties=True) if (
            self.text_path is not None and self.numpy_ready) else None
        run = RunContext(self.mock_settings, lambda _: None, execution_id=run_id,
                         retrieval=text_config, knowledge_graph=self.graph_config)
        lines, references = [], {}
        try:
            if run.retrieval:
                context = run.retrieval.retrieve(submission.patient_case, [], "GeneralMedicine")
                for hit in context.hits:
                    chunk = hit.chunk
                    references[chunk.source.title] = chunk.source.url
                    lines.append(f"{chunk.source.title}: {chunk.text}")
            if not lines:
                lines.append("No relevant text evidence was available in the local development corpus.")
            if run.knowledge_graph:
                context = run.knowledge_graph.retrieve(submission.patient_case, [], "GeneralMedicine")
                lines.extend(description for edge in context.edges
                             if (description := graph_reference_description(edge)))
                if not context.edges:
                    lines.append("No relevant PrimeKG associations were found in the development excerpt.")
            else:
                lines.append("The local PrimeKG excerpt is unavailable.")
            report = assemble_report(initial_state(submission.patient_case), run, "failed")
            result = self._result(run_id, report, run.metadata("failed", None), "mocked", None, LIMITED_NOTICE)
            return WorkflowResult(result.report, result.summary, LIMITED_NOTICE, (lines, references))
        finally:
            run.close()

    def _result(self, run_id, report, metadata, execution_mode, case_id, notice):
        if report.reproducibility.upstream_mode != execution_mode or metadata["mode"] != execution_mode:
            raise ValueError("Workflow mode mismatch.")
        if (report.reproducibility.upstream_run_id != metadata["run_id"]
                or metadata["execution_id"] != str(run_id) or report.case.case_id != case_id):
            raise ValueError("Workflow identity mismatch.")
        if report.execution.workflow_status != metadata["status"]:
            raise ValueError("Workflow status mismatch.")
        # Project only known fields and stage reason codes from private workflow metadata.
        reasons = {*ERROR_MESSAGES, "not_selected", "planner_failed", "context_limit"}
        stages = {
            name: StageSummary(status=stage["status"], reason=stage["reason"] if stage["reason"] in reasons else None,
                               attempt_count=stage["attempt_count"], retry_count=stage["retry_count"])
            for name, stage in metadata["stages"].items()
        }
        return WorkflowResult(report=report, summary=WorkflowSummary(
            upstream_run_id=metadata["run_id"], status=metadata["status"], model_attempt_count=metadata["attempt_count"],
            retry_count=metadata["retry_count"], usage=metadata["usage"], usage_coverage=metadata["usage_coverage"],
            latency_seconds=metadata["latency_seconds"], report_latency_seconds=report.reproducibility.report_latency_seconds,
            stages=stages,
        ), patient_notice=notice)
