"""Opt-in, one-case local Patient Workspace runner with administrative approval."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from hashlib import sha256
import os
from pathlib import Path
import stat
from threading import Lock
from time import monotonic

from .api.patient_live import source_fingerprint
from .api.schemas import PROFILES
from .config import Settings
from .consensus.schemas import ConsensusConfig
from .critic.schemas import CriticConfig
from .refinement_policy import (D_CUSTOM_REASSESSMENT_PROFILE, REASSESSMENT_PROMPT_VERSION,
                                TARGETED_REASSESSMENT_PROMPT)
from .kg.context import GraphConfig
from .local_llm import (DIAGNOSTIC_DISPATCH_LIMIT, DIAGNOSTIC_RESPONSE_BYTES, DIAGNOSTICS_VERSION,
                        INSTALL, MODEL, MODEL_REVISION, MODEL_SHA, NONTHINKING_SAMPLING, OUTPUT_CAPS, ROOT,
                        RUNTIME_REVISION, RUNTIME_SHA, SERVER_SHA, TEMPLATE_SHA, LocalLimits, LocalRuntime,
                        PrivateResponseDiagnostics, _private_install,
                        digest_file, strict_json)
from .main import run_planner
from .local_policy import VERSION, STAGE_LIMITS, reserve_seconds
from .rag.bge import DenseConfig, fingerprint, seal
from .rag.context import RetrievalConfig
from .rag.relevance import RelevancePolicy
from .report.patient import PatientIntake, chest_and_breathing
from .schemas import DEFAULT_SPECIALIST_RESPONSE_CONTRACT

POLICY = "medagentx-local-qwen3-advanced-v1"
NOTICE = "Generated locally for a supervised synthetic research case. Qualified clinical review is required."
LIMITS = LocalLimits()
DEMONSTRATION_POLICY = "medagentx-local-qwen3-demonstration-v1"
CUSTOM_DEMONSTRATION_STAGE = "D-CUSTOM"
CUSTOM_DEMONSTRATION_POLICY = "medagentx-local-qwen3-custom-demonstration-v8"
DEMONSTRATION_NOTICE = ("Local evidence-grounded demonstration. Planner and selected specialist assessments use "
                        "the local model. Consensus is deterministic and Critic performs structural and "
                        "provenance checks only. Medical claims remain semantically unverified. "
                        "Qualified clinical review is required.")
CUSTOM_DEMONSTRATION_NOTICE = (
    "Local synthetic demonstration. Planner, selected specialists, Consensus synthesis, and a bounded semantic "
    "Critic use the local model. Automated evidence review is provisional, may be partial, and does not establish "
    "clinical accuracy. PrimeKG associations are not patient-specific diagnostic proof. Qualified clinical review is required."
)
CASE_PATHS = {"L1": ROOT / "data/phase13a/stage-1.json", "L2": ROOT / "data/phase13a/stage-2.json"}
DEMONSTRATION_CASES = {
    "D1": CASE_PATHS["L1"],
    "D2": ROOT / "data/demonstrations/d2.json",
    "D3": ROOT / "data/demonstrations/d3.json",
    "D4": ROOT / "data/demonstrations/d4.json",
}


def is_demonstration_stage(stage):
    return isinstance(stage, str) and (stage in DEMONSTRATION_CASES or stage == CUSTOM_DEMONSTRATION_STAGE)


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def intake_digest(intake):
    return sha256(intake.model_dump_json().encode()).hexdigest()


def evidence_config():
    store = ROOT / ".medagentx"
    encoder = store / "phase12d"
    dense = DenseConfig(encoder / "venv/bin/python", encoder / "model", encoder / "v4-dense",
                        relevance=RelevancePolicy(), isolate_network=True)
    retrieval = RetrievalConfig(mode="bge_hybrid", dense=dense, timeout_seconds=20,
                                index_path=store / "medlineplus-2026-12-15/development-v4.sqlite")
    return retrieval, GraphConfig(store / "primekg-2.1/clinical.sqlite", clinical_ranking=True)


def custom_evidence_config():
    retrieval, graph = evidence_config()
    # Preserve isolated proposal tests that replace the whole evidence provider with
    # inert sentinels; the production path always returns the RetrievalConfig below.
    if not isinstance(retrieval, RetrievalConfig):
        return retrieval, graph
    return replace(retrieval, drug_label_path=ROOT / ".medagentx/drug-labels/openfda-v1.json",
                   context_bytes=6000), graph


def evidence_fingerprints(retrieval, graph):
    assets = {"text_sha256": digest_file(retrieval.index_path), "graph_sha256": digest_file(graph.artifact_path),
              "bge_index_sha256": seal(retrieval.dense.index), "bge_model": fingerprint(retrieval.dense.model)}
    for path, digest in ((retrieval.index_path, assets["text_sha256"]),
                         (graph.artifact_path, assets["graph_sha256"])):
        if path.with_suffix(f"{path.suffix}.sha256").read_text().strip() != digest:
            raise ValueError("A local evidence artifact seal did not match.")
    if (retrieval.dense.index / "sha256").read_text().strip() != assets["bge_index_sha256"]:
        raise ValueError("The local dense evidence seal did not match.")
    if retrieval.drug_label_path is not None:
        from .rag.drugs import DrugLabelIndex

        DrugLabelIndex(retrieval.drug_label_path)
        assets["drug_label_corpus_sha256"] = digest_file(retrieval.drug_label_path)
        seal_path = retrieval.drug_label_path.with_suffix(retrieval.drug_label_path.suffix + ".sha256")
        if seal_path.read_text(encoding="ascii").strip() != assets["drug_label_corpus_sha256"]:
            raise ValueError("The local drug-label corpus seal did not match.")
    return assets


def proposal(stage, intake, *, capture_raw_responses=False):
    if stage not in ("L1", "L1-R", "L2", "L3") and not is_demonstration_stage(stage):
        raise ValueError("Unknown local pilot stage.")
    if not isinstance(intake, PatientIntake):
        raise ValueError("Local proposals require a validated synthetic PatientIntake.")
    if type(capture_raw_responses) is not bool or (capture_raw_responses and stage != CUSTOM_DEMONSTRATION_STAGE):
        raise ValueError("Raw response diagnostics are available only for a D-CUSTOM synthetic proposal.")
    try:
        intake = PatientIntake.model_validate(intake.model_dump(mode="python"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Local proposals require a validated synthetic PatientIntake.") from exc
    if stage in DEMONSTRATION_CASES and PatientIntake.model_validate_json(DEMONSTRATION_CASES[stage].read_bytes()) != intake:
        raise ValueError("This synthetic intake is outside the approved local pilot.")
    result = {"status": "proposal_only", "policy": POLICY, "stage": stage,
            "intake_sha256": intake_digest(intake), "case_text_sha256": sha256(intake.case_text().encode()).hexdigest(),
            "source_sha256": source_fingerprint(),
            "evidence": evidence_fingerprints(*(custom_evidence_config() if stage == CUSTOM_DEMONSTRATION_STAGE
                                                else evidence_config())),
            "model_sha256": MODEL_SHA, "model_revision": MODEL_REVISION, "runtime_sha256": RUNTIME_SHA,
            "runtime_revision": RUNTIME_REVISION, "runtime_server_sha256": SERVER_SHA,
            "chat_template_sha256": TEMPLATE_SHA, "sampling": {**NONTHINKING_SAMPLING, "enable_thinking": False},
            "max_dispatches": LIMITS.calls, "max_attempts_per_stage": 1, "request_seconds": 240,
            "workflow_seconds": 900 if stage in ("L1", "L1-R") or is_demonstration_stage(stage) else 1200,
            "consensus_seconds": 180, "critic_seconds": 180,
            "request_input": LIMITS.request_input, "request_output": LIMITS.request_output,
            "workflow_input": LIMITS.workflow_input, "workflow_output": LIMITS.workflow_output}
    if is_demonstration_stage(stage):
        from . import prompts
        from .consensus.aggregate import HYPOTHESIS_EQUIVALENCE_POLICY, HYPOTHESIS_EQUIVALENCE_SHA256
        from .consensus.local_wire import (D_CUSTOM_SYNTHESIS_PROFILE, D_CUSTOM_SYNTHESIS_PROMPT,
                                           LocalSynthesis)
        from .critic.local_wire import (D_CUSTOM_COMPARE_PROMPT, D_CUSTOM_CRITIC_PROFILE,
                                        DCustomComparison)
        from .critic.schemas import AnswerBatch
        from .critic.workflow import ANSWER_PROMPT
        from .schemas import (LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT, EvidenceSpecialistOutput,
                              LocalStructuredSpecialistOutput, RoutedPlannerOutput)
        from .specialists._shared import (DRUG_LABEL_PROMPT, LOCAL_STRUCTURED_DIFFERENTIAL_PROMPT_V2)

        profile = PROFILES["evidence-grounded"]
        specialist_prompts = {
            role: getattr(prompts, role + "_PROMPT") + prompts.RAG_EVIDENCE_PROMPT + prompts.GRAPH_EVIDENCE_PROMPT
            for role in ("CARDIOLOGY", "NEUROLOGY", "PULMONOLOGY", "GASTROENTEROLOGY", "GENERAL_MEDICINE")
        }
        if stage == CUSTOM_DEMONSTRATION_STAGE:
            specialist_prompts = {name: value + LOCAL_STRUCTURED_DIFFERENTIAL_PROMPT_V2 + DRUG_LABEL_PROMPT
                                  for name, value in specialist_prompts.items()}
            specialist_schema = LocalStructuredSpecialistOutput
            response_contract = LOCAL_STRUCTURED_DIFFERENTIAL_RESPONSE_CONTRACT
            # One remaining call can be used for indexed synthesis. It is a separate
            # D-CUSTOM setting, not adaptive debate or semantic Critic verification.
            workflow_options = profile.model_copy(update={"consensus": "single", "critic": "cove"}).model_dump()
            prompt_bindings = {**specialist_prompts, "planner": prompts.PLANNER_PROMPT,
                               "consensus": D_CUSTOM_SYNTHESIS_PROMPT,
                               "critic_answer": ANSWER_PROMPT, "critic_compare": D_CUSTOM_COMPARE_PROMPT,
                               **{f"reassessment_{role}": prompt + TARGETED_REASSESSMENT_PROMPT
                                  for role, prompt in specialist_prompts.items()}}
            schemas = (RoutedPlannerOutput, specialist_schema, LocalSynthesis, AnswerBatch, DCustomComparison)
        else:
            specialist_schema = EvidenceSpecialistOutput
            response_contract = "legacy-l1"
            workflow_options = profile.model_dump()
            prompt_bindings = {**specialist_prompts, "planner": prompts.PLANNER_PROMPT}
            schemas = (RoutedPlannerOutput, specialist_schema)
        result.update(
            policy=(CUSTOM_DEMONSTRATION_POLICY if stage == CUSTOM_DEMONSTRATION_STAGE
                    else DEMONSTRATION_POLICY),
            profile=profile.profile, workflow_options=workflow_options,
            max_dispatches=6, response_contract=response_contract, optimized=False,
            context_tokens=LIMITS.context, threads=LIMITS.threads, startup_seconds=LIMITS.startup_seconds,
            minimum_available_kib=LIMITS.minimum_available_kib, gpu_layers=0,
            planner_output_cap=OUTPUT_CAPS["planner"], specialist_output_cap=1024,
            prompt_sha256={name: sha256(prompt.encode()).hexdigest()
                           for name, prompt in prompt_bindings.items()},
            schema_sha256={schema.__name__: sha256(json.dumps(schema.model_json_schema(), sort_keys=True,
                           separators=(",", ":")).encode()).hexdigest() for schema in schemas},
        )
        if stage == CUSTOM_DEMONSTRATION_STAGE:
            result["intake_payload"] = intake.model_dump(mode="json")
            result["response_policy_sha256"] = sha256(LOCAL_STRUCTURED_DIFFERENTIAL_PROMPT_V2.encode()).hexdigest()
            result.update(
                consensus_profile=D_CUSTOM_SYNTHESIS_PROFILE,
                consensus_mode="single",
                consensus_max_provider_attempts=1,
                consensus_output_cap=OUTPUT_CAPS["consensus"],
                critic_profile=D_CUSTOM_CRITIC_PROFILE,
                critic_mode="cove",
                critic_max_claims=6,
                critic_max_questions=6,
                critic_retrieve_extra=False,
                critic_max_retrieval_operations=0,
                critic_max_provider_attempts=2,
                critic_attempts_per_stage=1,
                critic_max_iterations=0,
                critic_context_bytes=24_576,
                critic_timeout_seconds=420,
                critic_reserved_output_tokens={
                    "critic_answer": OUTPUT_CAPS["critic_answer"],
                    "critic_compare": OUTPUT_CAPS.get("critic_compare", 1024),
                },
                refinement_profile=D_CUSTOM_REASSESSMENT_PROFILE,
                refinement_prompt_version=REASSESSMENT_PROMPT_VERSION,
                refinement_max_cycles=1,
                refinement_target_policy="critic-material-action-and-source-attributed-specialist-v1",
                execution_budget_policy="d-custom-17-call-one-cycle-reassessment-v1",
                max_dispatches=17,
                model_invocation_ceiling=17,
                reserved_downstream_invocations=10,
                workflow_seconds=4500,
                workflow_input=208_896,
                workflow_output=20_224,
                hypothesis_equivalence_policy=HYPOTHESIS_EQUIVALENCE_POLICY,
                hypothesis_equivalence_sha256=HYPOTHESIS_EQUIVALENCE_SHA256,
                diagnostics_policy=DIAGNOSTICS_VERSION,
                capture_raw_synthetic_responses=capture_raw_responses,
                diagnostic_max_response_bytes=DIAGNOSTIC_RESPONSE_BYTES,
                diagnostic_max_dispatches=17,
                drug_label_retrieval_profile="openfda-local-label-retrieval-v1",
                drug_label_context_bytes=6000,
            )
    if stage == "L1-R":
        from . import prompts
        from .consensus.workflow import COMPACT_SYNTHESIS_PROMPT, DEBATE_PROMPT
        from .critic.workflow import COMPACT_ANSWER_PROMPT, COMPACT_COMPARE_PROMPT, REFINE_PROMPT, RECHECK_PROMPT
        from .specialists._shared import LOCAL_DIFFERENTIAL_PROMPT
        from .schemas import LocalEvidenceSpecialistOutput, RoutedPlannerOutput
        from .consensus.schemas import Reconsideration, SynthesisDraft
        from .critic.schemas import AnswerBatch, Comparison, EditBatch, Recheck

        specialist_prompts = {
            role: getattr(prompts, role + "_PROMPT") + prompts.RAG_EVIDENCE_PROMPT
            + prompts.GRAPH_EVIDENCE_PROMPT + LOCAL_DIFFERENTIAL_PROMPT
            for role in ("CARDIOLOGY", "NEUROLOGY", "PULMONOLOGY", "GASTROENTEROLOGY", "GENERAL_MEDICINE")
        }
        bindings = {**specialist_prompts, "planner": prompts.PLANNER_PROMPT, "debate": DEBATE_PROMPT,
                    "consensus": COMPACT_SYNTHESIS_PROMPT, "critic_answer": COMPACT_ANSWER_PROMPT,
                    "critic_compare": COMPACT_COMPARE_PROMPT, "critic_refine": REFINE_PROMPT,
                    "critic_recheck": RECHECK_PROMPT}
        result.update(policy=VERSION, stage_limits={name: list(bounds) for name, bounds in STAGE_LIMITS.items()},
                      pre_critic_reserve_seconds=reserve_seconds("consensus"),
                      cleanup_reserve_seconds=reserve_seconds("critic_answer"),
                      prompt_sha256={name: sha256(prompt.encode()).hexdigest() for name, prompt in bindings.items()},
                      schema_sha256={schema.__name__: sha256(json.dumps(schema.model_json_schema(), sort_keys=True,
                          separators=(",", ":")).encode()).hexdigest() for schema in (
                              RoutedPlannerOutput, LocalEvidenceSpecialistOutput, SynthesisDraft, Reconsideration,
                              AnswerBatch, Comparison, EditBatch, Recheck)})
    return result


class LocalPatientPilot:
    def __init__(self, approval_path, approval_sha256, *, runtime_factory=None, runner=run_planner):
        self.approval_path = approval_path
        self.approval_sha256 = approval_sha256
        self.runtime_factory = runtime_factory
        self.runner = runner
        self._lock = Lock()
        self._worker = None
        self._closing = False

    def _read(self):
        path = self.approval_path
        if path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
            raise ValueError("Local authorization must be a private regular file.")
        with path.open("rb") as source:
            raw = source.read(65_537)
        if len(raw) > 65_536 or sha256(raw).hexdigest() != self.approval_sha256:
            raise ValueError("Local authorization fingerprint did not match.")
        approval = strict_json(raw)
        if not isinstance(approval, dict) or approval.get("status") != "authorized":
            raise ValueError("No local pilot authorization is active.")
        expiry = datetime.fromisoformat(approval.get("expires_at", ""))
        remaining = (expiry - datetime.now(timezone.utc)).total_seconds() if expiry.tzinfo else 0
        if not 0 < remaining <= 3600 or approval.get("private_local_evidence_approved") is not True:
            raise ValueError("Local pilot authorization expired or does not cover the evidence.")
        return approval

    @staticmethod
    def approved_configuration(approval):
        profile = PROFILES["evidence-grounded" if is_demonstration_stage(approval["stage"])
                           else "advanced-research"]
        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE:
            profile = profile.model_copy(update={"consensus": "single", "critic": "cove"})
        return profile, approval["max_dispatches"]

    def configuration(self):
        approval = self._read()
        if (INSTALL / f"{self.approval_sha256}.used").exists():
            raise ValueError("Local pilot authorization was consumed.")
        intake = self.expected_intake(approval.get("stage"), approval)
        return self.approved_configuration(self.validate(intake))

    def available(self):
        try:
            self.configuration()
            return True
        except (OSError, TypeError, ValueError):
            return False

    @staticmethod
    def expected_intake(stage, approval=None):
        if stage == CUSTOM_DEMONSTRATION_STAGE:
            if not isinstance(approval, dict) or approval.get("stage") != CUSTOM_DEMONSTRATION_STAGE:
                raise ValueError("A custom demonstration intake requires its validated approval payload.")
            payload = approval.get("intake_payload")
            if not isinstance(payload, dict):
                raise ValueError("The custom demonstration approval does not contain a normalized intake.")
            expected = PatientIntake.model_validate(payload)
            if _canonical_json(payload) != _canonical_json(expected.model_dump(mode="json")):
                raise ValueError("The custom demonstration intake payload is not canonical.")
            return expected
        expected = DEMONSTRATION_CASES.get(stage) or CASE_PATHS.get("L1" if stage == "L1-R" else stage)
        if stage == "L3":
            expected = ROOT / "data/phase13a/local-unseen-v1.json"
        if expected is None:
            raise ValueError("This synthetic intake is outside the approved local pilot.")
        return PatientIntake.model_validate_json(expected.read_bytes())

    def validate(self, intake):
        approval = self._read()
        stage = approval.get("stage")
        expected_intake = self.expected_intake(stage, approval)
        if expected_intake != intake:
            raise ValueError("This synthetic intake is outside the approved local pilot.")
        core = {k: v for k, v in approval.items() if k not in ("expires_at", "private_local_evidence_approved")}
        expected = {**proposal(
            stage, intake,
            capture_raw_responses=(approval.get("capture_raw_synthetic_responses", False)
                                   if stage == CUSTOM_DEMONSTRATION_STAGE else False),
        ), "status": "authorized"}
        if (core != expected or (is_demonstration_stage(stage)
                and _canonical_json(core) != _canonical_json(expected))):
            raise ValueError("Local approval does not bind the current source, evidence and limits.")
        return approval

    def run(self, intake, execution_id):
        started = monotonic()
        approval = self.validate(intake)
        _private_install(INSTALL)
        claim = INSTALL / f"{self.approval_sha256}.used"
        descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w") as marker:
            marker.write(str(execution_id) + "\n")
            marker.flush()
            os.fsync(marker.fileno())
        retrieval, graph = (custom_evidence_config() if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE
                            else evidence_config())
        profile, calls = self.approved_configuration(approval)
        consensus_attempts = (approval["consensus_max_provider_attempts"]
                              if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE else 1)
        limits = replace(LIMITS, calls=calls, request_input=approval["request_input"],
                         request_output=approval["request_output"], workflow_input=approval["workflow_input"],
                         workflow_output=approval["workflow_output"])
        if is_demonstration_stage(approval["stage"]):
            limits = replace(limits, context=approval["context_tokens"], threads=approval["threads"],
                             startup_seconds=approval["startup_seconds"],
                             minimum_available_kib=approval["minimum_available_kib"])
        with self._lock:
            if self._closing or self._worker is not None:
                raise ValueError("The local assessment worker is unavailable.")
            optimized = approval["policy"] == VERSION
            if self.runtime_factory is not None:
                self._worker = self.runtime_factory(limits)
            else:
                diagnostics = None
                if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE:
                    parent = INSTALL / "diagnostics"
                    parent.mkdir(mode=0o700, exist_ok=True)
                    parent_info = parent.lstat()
                    if (parent.is_symlink() or not parent.is_dir() or parent_info.st_uid != os.getuid()
                            or parent_info.st_mode & 0o077):
                        raise ValueError("The private diagnostics directory is not safe.")
                    diagnostics_dir = parent / str(execution_id)
                    diagnostics = PrivateResponseDiagnostics(
                        diagnostics_dir,
                        capture_raw=approval["capture_raw_synthetic_responses"],
                        max_dispatches=approval["diagnostic_max_dispatches"],
                        max_response_bytes=approval["diagnostic_max_response_bytes"],
                    )
                self._worker = LocalRuntime(limits, optimized=optimized, diagnostics=diagnostics)
        try:
            with self._worker as worker:
                remaining = approval["workflow_seconds"] - (monotonic() - started)
                if remaining < 0.001:
                    raise ValueError("The local workflow deadline expired during startup.")
                if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE:
                    critic_config = CriticConfig(
                        mode=profile.critic,
                        max_claims=approval["critic_max_claims"],
                        max_questions=approval["critic_max_questions"],
                        retrieve_extra=approval["critic_retrieve_extra"],
                        max_retrieval_operations=approval["critic_max_retrieval_operations"],
                        max_provider_attempts=approval["critic_max_provider_attempts"],
                        attempts_per_stage=approval["critic_attempts_per_stage"],
                        max_iterations=approval["critic_max_iterations"],
                        context_bytes=approval["critic_context_bytes"],
                        timeout_seconds=approval["critic_timeout_seconds"],
                    )
                else:
                    critic_config = CriticConfig(mode=profile.critic, timeout_seconds=approval["critic_seconds"])
                return self.runner(
                    intake.case_text(), case_id=f"local-{approval['stage']}", execution_id=execution_id,
                    settings=Settings(planner_model=MODEL, request_timeout=approval["request_seconds"], run_budget=remaining,
                                      max_attempts=approval["max_attempts_per_stage"]),
                    invoker=worker, retrieval=retrieval, knowledge_graph=graph,
                    consensus=ConsensusConfig(mode=profile.consensus,
                                              synthesis_attempts=consensus_attempts,
                                              timeout_seconds=approval["consensus_seconds"]),
                    critic=critic_config, report=True,
                    local_provider=True, optimize_local=optimized, require_cardiology=chest_and_breathing(intake.case_text()),
                    specialist_response_contract=(approval["response_contract"]
                        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE
                        else DEFAULT_SPECIALIST_RESPONSE_CONTRACT),
                    consensus_profile=(approval["consensus_profile"]
                        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE else "deterministic-v1"),
                    max_model_invocations=(approval["model_invocation_ceiling"]
                        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE else None),
                    reserved_model_invocations=(approval.get("reserved_downstream_invocations", 2)
                        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE else 0),
                    critic_profile=(approval["critic_profile"]
                        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE else "default-v1"),
                    refinement_profile=(approval.get("refinement_profile", "disabled")
                        if approval["stage"] == CUSTOM_DEMONSTRATION_STAGE else "disabled"),
                )
        finally:
            with self._lock:
                self._worker = None

    def cancel(self):
        with self._lock:
            self._closing = True
            if self._worker is not None:
                self._worker.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--proposal-intake", type=Path,
                        help="Generate a D-CUSTOM proposal from an owner-controlled synthetic intake JSON file only.")
    parser.add_argument("--capture-raw-synthetic-responses", action="store_true",
                        help="Bind owner-only raw response capture into a proposal; proposal generation only.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.proposal_intake is not None:
        if args.approval is not None or args.approval_sha256 is not None:
            parser.error("Proposal generation cannot be combined with execution approval arguments.")
        path = args.proposal_intake.expanduser()
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as source:
                metadata = os.fstat(source.fileno())
                if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid()
                        or metadata.st_mode & 0o077):
                    raise ValueError("intake file must be a private regular file owned by this user")
                raw = source.read(65_537)
            if len(raw) > 65_536:
                raise ValueError("intake is too large")
            intake = PatientIntake.model_validate(strict_json(raw))
            draft = proposal(CUSTOM_DEMONSTRATION_STAGE, intake,
                             capture_raw_responses=args.capture_raw_synthetic_responses)
        except (OSError, TypeError, ValueError):
            parser.error("The proposal intake is not a valid synthetic PatientIntake.")
        print(json.dumps(draft, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.approval is None or args.approval_sha256 is None:
        parser.error("Execution requires an existing approval and its SHA-256.")
    from uvicorn import run
    from .api.config import load_api_settings
    from .api.main import create_app

    pilot = LocalPatientPilot(args.approval, args.approval_sha256)
    if not pilot.available():
        parser.error("A current, unused local pilot approval is required.")
    settings = load_api_settings().model_copy(update={"enable_live": False, "enable_patient_demo": False,
                                                       "max_concurrent_runs": 1, "max_queued_runs": 0})
    run(create_app(settings, local_patient=pilot), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
