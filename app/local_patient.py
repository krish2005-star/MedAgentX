"""Opt-in, one-case local Patient Workspace runner with administrative approval."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from hashlib import sha256
import os
from pathlib import Path
from threading import Lock
from time import monotonic

from .api.patient_live import source_fingerprint
from .api.schemas import PROFILES
from .config import Settings
from .consensus.schemas import ConsensusConfig
from .critic.schemas import CriticConfig
from .kg.context import GraphConfig
from .local_llm import (INSTALL, MODEL, MODEL_REVISION, MODEL_SHA, NONTHINKING_SAMPLING, OUTPUT_CAPS, ROOT, RUNTIME_REVISION,
                        RUNTIME_SHA, SERVER_SHA, TEMPLATE_SHA, LocalLimits, LocalRuntime, _private_install,
                        digest_file, strict_json)
from .main import run_planner
from .local_policy import VERSION, STAGE_LIMITS, reserve_seconds
from .rag.bge import DenseConfig, fingerprint, seal
from .rag.context import RetrievalConfig
from .rag.relevance import RelevancePolicy
from .report.patient import PatientIntake, chest_and_breathing

POLICY = "medagentx-local-qwen3-advanced-v1"
NOTICE = "Generated locally for a supervised synthetic research case. Qualified clinical review is required."
LIMITS = LocalLimits()
DEMONSTRATION_POLICY = "medagentx-local-qwen3-demonstration-v1"
DEMONSTRATION_NOTICE = ("Local evidence-grounded demonstration. Planner and selected specialist assessments use "
                        "the local model. Consensus is deterministic and Critic performs structural and "
                        "provenance checks only. Medical claims remain semantically unverified. "
                        "Qualified clinical review is required.")
CASE_PATHS = {"L1": ROOT / "data/phase13a/stage-1.json", "L2": ROOT / "data/phase13a/stage-2.json"}
DEMONSTRATION_CASES = {
    "D1": CASE_PATHS["L1"],
    "D2": ROOT / "data/demonstrations/d2.json",
    "D3": ROOT / "data/demonstrations/d3.json",
    "D4": ROOT / "data/demonstrations/d4.json",
}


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


def evidence_fingerprints(retrieval, graph):
    assets = {"text_sha256": digest_file(retrieval.index_path), "graph_sha256": digest_file(graph.artifact_path),
              "bge_index_sha256": seal(retrieval.dense.index), "bge_model": fingerprint(retrieval.dense.model)}
    for path, digest in ((retrieval.index_path, assets["text_sha256"]),
                         (graph.artifact_path, assets["graph_sha256"])):
        if path.with_suffix(f"{path.suffix}.sha256").read_text().strip() != digest:
            raise ValueError("A local evidence artifact seal did not match.")
    if (retrieval.dense.index / "sha256").read_text().strip() != assets["bge_index_sha256"]:
        raise ValueError("The local dense evidence seal did not match.")
    return assets


def proposal(stage, intake):
    if stage not in ("L1", "L1-R", "L2", "L3") and stage not in DEMONSTRATION_CASES:
        raise ValueError("Unknown local pilot stage.")
    if stage in DEMONSTRATION_CASES and PatientIntake.model_validate_json(DEMONSTRATION_CASES[stage].read_bytes()) != intake:
        raise ValueError("This synthetic intake is outside the approved local pilot.")
    result = {"status": "proposal_only", "policy": POLICY, "stage": stage,
            "intake_sha256": intake_digest(intake), "case_text_sha256": sha256(intake.case_text().encode()).hexdigest(),
            "source_sha256": source_fingerprint(), "evidence": evidence_fingerprints(*evidence_config()),
            "model_sha256": MODEL_SHA, "model_revision": MODEL_REVISION, "runtime_sha256": RUNTIME_SHA,
            "runtime_revision": RUNTIME_REVISION, "runtime_server_sha256": SERVER_SHA,
            "chat_template_sha256": TEMPLATE_SHA, "sampling": {**NONTHINKING_SAMPLING, "enable_thinking": False},
            "max_dispatches": LIMITS.calls, "max_attempts_per_stage": 1, "request_seconds": 240,
            "workflow_seconds": 900 if stage in ("L1", "L1-R") or stage in DEMONSTRATION_CASES else 1200,
            "consensus_seconds": 180, "critic_seconds": 180,
            "request_input": LIMITS.request_input, "request_output": LIMITS.request_output,
            "workflow_input": LIMITS.workflow_input, "workflow_output": LIMITS.workflow_output}
    if stage in DEMONSTRATION_CASES:
        from . import prompts
        from .schemas import EvidenceSpecialistOutput, RoutedPlannerOutput

        profile = PROFILES["evidence-grounded"]
        specialist_prompts = {
            role: getattr(prompts, role + "_PROMPT") + prompts.RAG_EVIDENCE_PROMPT + prompts.GRAPH_EVIDENCE_PROMPT
            for role in ("CARDIOLOGY", "NEUROLOGY", "PULMONOLOGY", "GASTROENTEROLOGY", "GENERAL_MEDICINE")
        }
        result.update(
            policy=DEMONSTRATION_POLICY, profile=profile.profile, workflow_options=profile.model_dump(),
            max_dispatches=6, response_contract="legacy-l1", optimized=False,
            context_tokens=LIMITS.context, threads=LIMITS.threads, startup_seconds=LIMITS.startup_seconds,
            minimum_available_kib=LIMITS.minimum_available_kib, gpu_layers=0,
            planner_output_cap=OUTPUT_CAPS["planner"], specialist_output_cap=1024,
            prompt_sha256={name: sha256(prompt.encode()).hexdigest() for name, prompt in
                           {**specialist_prompts, "planner": prompts.PLANNER_PROMPT}.items()},
            schema_sha256={schema.__name__: sha256(json.dumps(schema.model_json_schema(), sort_keys=True,
                           separators=(",", ":")).encode()).hexdigest() for schema in
                           (RoutedPlannerOutput, EvidenceSpecialistOutput)},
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
        profile = PROFILES["evidence-grounded" if approval["stage"] in DEMONSTRATION_CASES else "advanced-research"]
        return profile, approval["max_dispatches"]

    def configuration(self):
        approval = self._read()
        if (INSTALL / f"{self.approval_sha256}.used").exists():
            raise ValueError("Local pilot authorization was consumed.")
        intake = self.expected_intake(approval.get("stage"))
        return self.approved_configuration(self.validate(intake))

    def available(self):
        try:
            self.configuration()
            return True
        except (OSError, TypeError, ValueError):
            return False

    @staticmethod
    def expected_intake(stage):
        expected = DEMONSTRATION_CASES.get(stage) or CASE_PATHS.get("L1" if stage == "L1-R" else stage)
        if stage == "L3":
            expected = ROOT / "data/phase13a/local-unseen-v1.json"
        if expected is None:
            raise ValueError("This synthetic intake is outside the approved local pilot.")
        return PatientIntake.model_validate_json(expected.read_bytes())

    def validate(self, intake):
        approval = self._read()
        stage = approval.get("stage")
        if self.expected_intake(stage) != intake:
            raise ValueError("This synthetic intake is outside the approved local pilot.")
        core = {k: v for k, v in approval.items() if k not in ("expires_at", "private_local_evidence_approved")}
        expected = {**proposal(stage, intake), "status": "authorized"}
        if (core != expected or (stage in DEMONSTRATION_CASES and
                json.dumps(core, sort_keys=True) != json.dumps(expected, sort_keys=True))):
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
        retrieval, graph = evidence_config()
        profile, calls = self.approved_configuration(approval)
        limits = replace(LIMITS, calls=calls, request_input=approval["request_input"],
                         request_output=approval["request_output"], workflow_input=approval["workflow_input"],
                         workflow_output=approval["workflow_output"])
        if approval["stage"] in DEMONSTRATION_CASES:
            limits = replace(limits, context=approval["context_tokens"], threads=approval["threads"],
                             startup_seconds=approval["startup_seconds"],
                             minimum_available_kib=approval["minimum_available_kib"])
        with self._lock:
            if self._closing or self._worker is not None:
                raise ValueError("The local assessment worker is unavailable.")
            optimized = approval["policy"] == VERSION
            self._worker = (self.runtime_factory(limits) if self.runtime_factory is not None
                            else LocalRuntime(limits, optimized=optimized))
        try:
            with self._worker as worker:
                remaining = approval["workflow_seconds"] - (monotonic() - started)
                if remaining < 0.001:
                    raise ValueError("The local workflow deadline expired during startup.")
                return self.runner(
                    intake.case_text(), case_id=f"local-{approval['stage']}", execution_id=execution_id,
                    settings=Settings(planner_model=MODEL, request_timeout=approval["request_seconds"], run_budget=remaining,
                                      max_attempts=approval["max_attempts_per_stage"]),
                    invoker=worker, retrieval=retrieval, knowledge_graph=graph,
                    consensus=ConsensusConfig(mode=profile.consensus, timeout_seconds=approval["consensus_seconds"]),
                    critic=CriticConfig(mode=profile.critic, timeout_seconds=approval["critic_seconds"]), report=True,
                    local_provider=True, optimize_local=optimized, require_cardiology=chest_and_breathing(intake.case_text()),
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
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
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
