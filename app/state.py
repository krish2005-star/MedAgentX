from datetime import datetime, timezone
from time import monotonic, sleep
from typing import NotRequired, TypedDict
from uuid import UUID, uuid4

from .config import ConfigurationError, Settings, load_settings
from .consensus.schemas import ConsensusConfig, ConsensusOutput
from .critic.schemas import CriticConfig, CriticOutput
from .gemini import GeminiTransport, Invoker, ModelCalls, sdk_versions
from .kg.context import GraphConfig, GraphSession
from .local_policy import QUALIFICATION_WORKFLOW_SECONDS
from .rag.context import RetrievalConfig, RetrievalSession
from .report.schemas import ClinicalReport
from .schemas import PlannerOutput, SpecialistOutput


class PlannerState(TypedDict):
    patient_case: str
    planner_output: PlannerOutput | None
    specialist_outputs: dict[str, SpecialistOutput]
    errors: list[str]
    metadata: dict
    consensus_output: NotRequired[ConsensusOutput]
    critic_output: NotRequired[CriticOutput]
    report: NotRequired[ClinicalReport]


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
        self.critic_config = critic if critic is not None else CriticConfig()
        self.critic_metadata = None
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
        if self.local_provider and hasattr(self.invoker, "provenance"):
            result["local_runtime"] = self.invoker.provenance()
        if self.retrieval is not None:
            result["retrieval"] = self.retrieval.metadata()
        if self.consensus_metadata is not None:
            result["consensus"] = self.consensus_metadata
        if self.critic_metadata is not None:
            result["critic"] = self.critic_metadata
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
