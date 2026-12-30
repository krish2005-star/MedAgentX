from datetime import datetime, timezone
from time import monotonic, sleep
from typing import NotRequired, TypedDict
from uuid import UUID, uuid4

from .config import ConfigurationError, Settings, load_settings
from .consensus.schemas import ConsensusConfig, ConsensusOutput
from .consensus.local_wire import D_CUSTOM_SYNTHESIS_PROFILE
from .critic.schemas import CriticConfig, CriticOutput
from .gemini import GeminiTransport, Invoker, ModelCalls, sdk_versions
from .kg.context import GraphConfig, GraphSession
from .local_policy import QUALIFICATION_WORKFLOW_SECONDS
from .rag.context import RetrievalConfig, RetrievalSession
from .report.schemas import ClinicalReport
from .refinement_policy import D_CUSTOM_REASSESSMENT_PROFILE
from .schemas import (DEFAULT_SPECIALIST_RESPONSE_CONTRACT, LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
                      LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT,
                      PlannerOutput, SpecialistOutput)


class PlannerState(TypedDict):
    patient_case: str
    planner_output: PlannerOutput | None
    specialist_outputs: dict[str, SpecialistOutput]
    errors: list[str]
    metadata: dict
    consensus_output: NotRequired[ConsensusOutput]
    critic_output: NotRequired[CriticOutput]
    report: NotRequired[ClinicalReport]
    initial_consensus_output: NotRequired[ConsensusOutput]
    initial_critic_output: NotRequired[CriticOutput]
    reassessment_outputs: NotRequired[dict[str, SpecialistOutput]]
    revised_consensus_output: NotRequired[ConsensusOutput]
    reverification_critic_output: NotRequired[CriticOutput]
    refinement_outcome: NotRequired[dict]


def initial_state(patient_case: str) -> PlannerState:
    return {
        "patient_case": patient_case,
        "planner_output": None,
        "specialist_outputs": {},
        "errors": [],
        "metadata": {},
    }


def valid_case(patient_case: object) -> bool:
    return isinstance(patient_case, str) and bool(patient_case.strip())


def workflow_status(state: PlannerState) -> str:
    plan = state["planner_output"]
    outputs = state["specialist_outputs"]
    if plan is None or not outputs:
        return "failed"
    return "complete" if set(plan.selected_specialists) == outputs.keys() else "partial"


class RunContext:
    def __init__(
        self,
        settings: Settings | None = None,
        invoker: Invoker | None = None,
        execution_id: UUID | None = None,
        retrieval: RetrievalConfig | None = None,
        knowledge_graph: GraphConfig | None = None,
        consensus: ConsensusConfig | None = None,
        case_id: str | None = None,
        critic: CriticConfig | None = None,
        report: bool = False,
        strict_responses: bool = False,
        guarded_provider: bool = False,
        require_cardiology: bool = False,
        live_evidence=None,
        local_provider: bool = False,
        optimize_local: bool = False,
        compact_local: bool = False,
        specialist_response_contract: str = DEFAULT_SPECIALIST_RESPONSE_CONTRACT,
        consensus_profile: str = "deterministic-v1",
        max_model_invocations: int | None = None,
        reserved_model_invocations: int = 0,
        critic_profile: str = "default-v1",
        refinement_profile: str = "disabled",
    ):
        if execution_id is not None and not isinstance(execution_id, UUID):
            raise ValueError("The study execution ID must be a UUID.")
        if local_provider and (invoker is None or settings is None or guarded_provider or live_evidence is not None
                               or settings.api_key is not None):
            raise ValueError("Local execution requires a dedicated credential-free invoker.")
        if optimize_local and not local_provider:
            raise ValueError("The local candidate requires local execution.")
        if compact_local and not optimize_local:
            raise ValueError("Compact specialist output requires the optimized local workflow.")
        if specialist_response_contract not in (DEFAULT_SPECIALIST_RESPONSE_CONTRACT,
                                                 LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
                                                 LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT):
            raise ValueError("Unsupported specialist response contract.")
        if specialist_response_contract != DEFAULT_SPECIALIST_RESPONSE_CONTRACT and not local_provider:
            raise ValueError("The differential response contract requires local execution.")
        if specialist_response_contract != DEFAULT_SPECIALIST_RESPONSE_CONTRACT and (optimize_local or compact_local):
            raise ValueError("The differential response contract is independent of local optimization.")
        if consensus_profile not in ("deterministic-v1", D_CUSTOM_SYNTHESIS_PROFILE):
            raise ValueError("Unsupported consensus profile.")
        if consensus_profile != "deterministic-v1" and (
            not local_provider or specialist_response_contract not in (LOCAL_DIFFERENTIAL_RESPONSE_CONTRACT,
                                                                         LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT)
            or optimize_local or compact_local
        ):
            raise ValueError("The D-CUSTOM synthesis profile requires its separately bound local contract.")
        if max_model_invocations is not None and (
            type(max_model_invocations) is not int or not 1 <= max_model_invocations <= 17
        ):
            raise ValueError("The local model invocation ceiling must be between one and seventeen.")
        if consensus_profile == D_CUSTOM_SYNTHESIS_PROFILE and max_model_invocations is None:
            raise ValueError("The D-CUSTOM synthesis profile requires an explicit model-call ceiling.")
        if consensus_profile == D_CUSTOM_SYNTHESIS_PROFILE and (
            settings.max_attempts != 1 or consensus is None or consensus.mode != "single"
            or consensus.synthesis_attempts != 1
        ):
            raise ValueError("D-CUSTOM requires one attempt per stage and one bounded single synthesis stage.")
        if type(reserved_model_invocations) is not int or not 0 <= reserved_model_invocations <= 10:
            raise ValueError("Invalid downstream model invocation reservation.")
        if refinement_profile not in ("disabled", D_CUSTOM_REASSESSMENT_PROFILE):
            raise ValueError("Unsupported D-CUSTOM refinement profile.")
        if critic_profile not in ("default-v1", "d-custom-semantic-critic-v1"):
            raise ValueError("Unsupported Critic profile.")
        if critic is not None and critic.timeout_seconds > 180 and critic_profile != "d-custom-semantic-critic-v1":
            raise ValueError("The extended Critic deadline is reserved for the D-CUSTOM semantic profile.")
        if critic_profile == "d-custom-semantic-critic-v1" and (
            consensus_profile != D_CUSTOM_SYNTHESIS_PROFILE
            or critic is None or critic.mode != "cove" or critic.max_provider_attempts != 2
            or critic.attempts_per_stage != 1 or critic.max_iterations != 0
            or critic.timeout_seconds != 420
            or critic.retrieve_extra or critic.max_retrieval_operations != 0
        ):
            raise ValueError("The D-CUSTOM semantic Critic requires its separately bounded profile.")
        if refinement_profile == D_CUSTOM_REASSESSMENT_PROFILE and (
            consensus_profile != D_CUSTOM_SYNTHESIS_PROFILE or critic_profile != "d-custom-semantic-critic-v1"
            or reserved_model_invocations != 10 or max_model_invocations != 17
            or settings.max_attempts != 1 or settings.run_budget > 4500
        ):
            raise ValueError("D-CUSTOM reassessment requires its separately versioned 17-call one-cycle policy.")
        if refinement_profile == "disabled" and critic_profile == "d-custom-semantic-critic-v1" and (
            max_model_invocations != 9 or reserved_model_invocations != 2 or settings.run_budget > 2400
        ):
            raise ValueError("The existing D-CUSTOM semantic Critic profile remains bound to its nine-call policy.")
        self.consensus_profile = consensus_profile
        self.max_model_invocations = max_model_invocations
        self.reserved_model_invocations = reserved_model_invocations
        self.critic_profile = critic_profile
        self.refinement_profile = refinement_profile
        self.specialist_response_contract = specialist_response_contract
        self.optimize_local = optimize_local
        self.compact_local = compact_local
        self.local_qualification = compact_local and getattr(invoker, "qualification", False) is True
        self.local_constraints = self.local_qualification and getattr(invoker, "constrained", False) is True
        if self.local_qualification and settings.run_budget > QUALIFICATION_WORKFLOW_SECONDS:
            raise ValueError("The local qualification workflow exceeds its research deadline.")
        self.settings = settings
        self.invoker = invoker
        self.strict_responses = strict_responses
        self.require_cardiology = require_cardiology
        self.local_provider = local_provider
        self.mocked = invoker is not None and not guarded_provider and not local_provider
        self.execution_mode = "local" if local_provider else "mocked" if self.mocked else "gemini"
        self.execution_id = execution_id
        self.run_id = uuid4()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.clock = monotonic
        self.started = self.clock()
        self.calls = None
        self.transport = None
        self.stages = {}
        if (retrieval and retrieval.index_path and retrieval.index_path.suffix == ".sqlite"
                and (invoker is None or guarded_provider)):
            raise ValueError("The persistent reference index is restricted to offline invocations.")
        if (retrieval is not None or knowledge_graph is not None) and (invoker is None or guarded_provider):
            from .live_evidence import LiveEvidence

            if not guarded_provider or not isinstance(live_evidence, LiveEvidence):
                raise ValueError("Provider retrieval requires an approved evidence snapshot.")
            live_evidence.validate(retrieval, knowledge_graph)
        self.retrieval = RetrievalSession(retrieval) if retrieval is not None else None
        self.knowledge_graph = GraphSession(knowledge_graph) if knowledge_graph is not None else None
        self.consensus_config = consensus if consensus is not None else ConsensusConfig()
        self.case_id = case_id
        self.consensus_metadata = None
        self.consensus_metadata_history = []
        self.critic_config = critic if critic is not None else CriticConfig()
        self.critic_metadata = None
        self.critic_metadata_history = []
        self.report_enabled = report
        self.report_metadata = None
        self.report_review = None

    def prepare(self) -> ModelCalls:
        if self.calls is not None:
            return self.calls
        if self.settings is None:
            self.settings = Settings(planner_model="gemini-offline-fixture") if self.mocked else load_settings()
        if self.invoker is None:
            key = self.settings.api_key
            if key is None or not key.get_secret_value().strip():
                raise ConfigurationError("Set GOOGLE_API_KEY or GEMINI_API_KEY.")
            self.transport = GeminiTransport(key)
            self.invoker = self.transport
        self.calls = ModelCalls(
            self.settings, self.invoker, self.started + self.settings.run_budget,
            clock=self.clock, sleeper=sleep, scope=self.case_id, strict_responses=self.strict_responses,
            local=self.local_provider, optimize_local=self.optimize_local,
        )
        self.calls.stages = self.stages
        return self.calls

    def record(self, stage: str, status: str, reason: str) -> None:
        self.stages[stage] = {
            "status": status,
            "reason": reason,
            "latency_seconds": None,
            "attempt_count": 0,
            "retry_count": 0,
            "attempts": [],
        }

    def close(self) -> None:
        if self.retrieval is not None:
            self.retrieval.close()
        if self.knowledge_graph is not None:
            self.knowledge_graph.close()
        if self.transport is not None:
            self.transport.close()

    def metadata(self, status: str, plan: PlannerOutput | None) -> dict:
        all_attempts = [attempt for stage in self.stages.values() for attempt in stage["attempts"]]
        usages = [attempt["usage"] for attempt in all_attempts if attempt["usage"] is not None]
        observed = {}
        coverage = {}
        for field in ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens", "reasoning_tokens"):
            counts = [usage[field] for usage in usages if usage[field] is not None]
            observed[field] = sum(counts) if counts else None
            coverage[field] = len(counts)
        policy = None
        if self.settings is not None:
            policy = self.settings.model_dump()
        result = {
            "schema_version": 1,
            "run_id": str(self.run_id),
            "execution_id": str(self.execution_id) if self.execution_id else None,
            "started_at_utc": self.started_at,
            "latency_seconds": self.clock() - self.started,
            "status": status,
            "mode": self.execution_mode,
            "provider": "llama.cpp" if self.local_provider else "google_genai",
            "dependencies": {} if self.local_provider else sdk_versions(),
            "settings": policy,
            "complexity": plan.complexity if plan else None,
            "selected_specialists": plan.selected_specialists if plan else [],
            "stages": self.stages,
            "attempt_count": len(all_attempts),
            "retry_count": sum(stage["retry_count"] for stage in self.stages.values()),
            "usage": observed,
            "usage_coverage": coverage,
            "attempts_with_usage": len(usages),
            "estimated_cost": None,
        }
        if self.specialist_response_contract != DEFAULT_SPECIALIST_RESPONSE_CONTRACT:
            result["specialist_response_contract"] = self.specialist_response_contract
            result["specialist_differential_statuses"] = {
                role: stage["differential_status"] for role, stage in self.stages.items()
                if role != "planner" and "differential_status" in stage
            }
        if self.consensus_profile != "deterministic-v1":
            result["consensus_profile"] = self.consensus_profile
            result["max_model_invocations"] = self.max_model_invocations
            result["reserved_model_invocations"] = self.reserved_model_invocations
        if self.critic_profile != "default-v1":
            result["critic_profile"] = self.critic_profile
        if self.refinement_profile != "disabled":
            result["refinement_profile"] = self.refinement_profile
        if self.local_provider and hasattr(self.invoker, "provenance"):
            result["local_runtime"] = self.invoker.provenance()
        if self.retrieval is not None:
            result["retrieval"] = self.retrieval.metadata()
        if self.consensus_metadata is not None:
            result["consensus"] = self.consensus_metadata
        if self.consensus_metadata_history:
            result["consensus_passes"] = self.consensus_metadata_history
        if self.critic_metadata is not None:
            result["critic"] = self.critic_metadata
        if self.critic_metadata_history:
            result["critic_passes"] = self.critic_metadata_history
        if self.knowledge_graph is not None:
            result["knowledge_graph"] = self.knowledge_graph.metadata()
            result["evidence_availability"] = {}
            for role, graph_stage in self.knowledge_graph.stages.items():
                modalities = {"graph": graph_stage["status"]}
                if self.retrieval is not None and role in self.retrieval.stages:
                    modalities["text"] = self.retrieval.stages[role]["status"]
                available = sum(value == "available" for value in modalities.values())
                if not available:
                    status = "evidence_free"
                else:
                    status = "available" if available == len(modalities) else "degraded"
                result["evidence_availability"][role] = {"status": status, **modalities}
        if self.report_metadata is not None:
            result["report"] = self.report_metadata
        return result
