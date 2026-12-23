"""One approved synthetic assessment using the shared guarded Gemini ledger."""

from contextlib import contextmanager, closing
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Literal
import sqlite3
from time import time

from app.api.schemas import PROFILES
from app.gemini import GEMINI_API_ORIGIN, GeminiTransport, sdk_versions
from app.kg.context import GraphConfig
from app.live_evidence import APPROVED_INVENTORY, asset_hashes, snapshot
from app.rag.corpus import read_json
from app.rag.context import RetrievalConfig
from app.report.patient import chest_and_breathing
from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from evaluation.live_pilot import Ledger
from evaluation.phase9 import digest
from evaluation.pilot_quota import MAX_RPM, PILOT_DIRECTORY, PILOT_MODEL, QUOTA_DATABASE, attach_quota, quota_snapshot
from evaluation.stage_b_policy import Approval, StopPilot, strict_json

CEILING = 13  # Planner + five specialists + two debate turns + synthesis + four Critic operations.
ARM = "patient-demo"
ROOT = Path(__file__).resolve().parents[2]
PILOT_CASES = ROOT / "data" / "phase13a"


class PatientApproval(Approval):
    pilot_stage: Literal["stage-1", "stage-2", "stage-3"]
    pilot_purpose: Literal["private-supervised-synthetic-research-only"]
    evidence_permission_attestation: Literal[True]
    provider_scope_attestation: Literal[True]
    prior_stage_review_sha256: str | None = None


def configured_evidence():
    raw = os.environ.get("MEDAGENTX_PATIENT_EVIDENCE_DIR")
    if raw:
        directory = Path(raw)
        try:
            if asset_hashes(directory) == read_json(APPROVED_INVENTORY, 8192):
                return directory
        except (OSError, ValueError):
            return None
    return None


def source_fingerprint():
    paths = sorted((*ROOT.glob("app/**/*.py"), *ROOT.glob("evaluation/**/*.py"), *PILOT_CASES.glob("*.json")))
    return digest({str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in paths})


def load_approval(case, directory):
    approval_file = os.environ.get("MEDAGENTX_PATIENT_APPROVAL")
    expected = os.environ.get("MEDAGENTX_PATIENT_APPROVAL_SHA256")
    if not approval_file or not expected:
        raise ValueError("Synthetic assessment authorization is absent.")
    raw = Path(approval_file).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Synthetic assessment authorization fingerprint mismatch.")
    approval = PatientApproval.model_validate(strict_json(raw))
    validate_patient_approval(approval, case, directory)
    return approval, expected


def validate_patient_approval(approval, case, directory):
    from app.report.patient import PatientIntake

    reviewed = PatientIntake.model_validate(strict_json((PILOT_CASES / f"{approval.pilot_stage}.json").read_bytes()))
    limits = approval.limits
    previous = approval.prior_stage_review_sha256
    if (
        approval.kind != "patient-demo-v2" or approval.origin != GEMINI_API_ORIGIN
        or case != reviewed.case_text()
        or (approval.pilot_stage == "stage-1" and previous is not None)
        or (approval.pilot_stage != "stage-1" and (
            previous is None or len(previous) != 64 or not set(previous) <= set("0123456789abcdef")
        ))
        or approval.model != PILOT_MODEL or approval.sdk_versions != sdk_versions()
        or approval.source_sha256 != source_fingerprint()
        or approval.protocol_sha256 != digest(PROFILES["advanced-research"].model_dump(mode="json"))
        or approval.dataset_sha256 != sha256(case.encode()).hexdigest()
        or approval.schedule != [[ARM, approval.pilot_stage]] or not approval.approved_revisions
        or [item.model_dump() for item in approval.prompt_bindings] != prompt_bindings()
        or approval.case_hashes != {approval.pilot_stage: sha256(case.encode()).hexdigest()}
        or approval.assets != asset_hashes(directory)
        or limits.request_input > 40_000 or limits.request_output > 2048
        or limits.workflow_input > 180_000 or limits.workflow_output > 26_624
        or limits.experiment_tokens > 206_624 or limits.spending_nanos > 130_000_000 or limits.currency != "USD"
        or not approval.other_traffic_paused or not 0 <= time() - approval.verified_at_epoch <= 900
        or approval.rpm > MAX_RPM or approval.limits.input_tpm > 250_000
        or approval.quota != quota_snapshot(approval.quota.get("project_requests_used"), CEILING)
        or not all(value.strip() for value in (approval.rights_review, approval.pricing_review,
                                               approval.provider_bounds_review, approval.limits.currency))
    ):
        raise ValueError("Synthetic assessment authorization is invalid or expired.")


def assets_for(text_path, graph_path):
    return {"text_corpus": sha256(text_path.read_bytes()).hexdigest(),
            "graph_artifact": sha256(graph_path.read_bytes()).hexdigest()}


@contextmanager
def authorized_invoker(approval, approval_hash, settings):
    directory = PILOT_DIRECTORY / "patient-demo-v2"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if approval.pilot_stage != "stage-1":
        number = int(approval.pilot_stage[-1]) - 1
        review = directory / f"stage-{number}-review.json"
        if (not review.is_file() or review.is_symlink()
                or sha256(review.read_bytes()).hexdigest() != approval.prior_stage_review_sha256):
            raise StopPilot("previous_stage_review_required")
    database = directory / f"{approval.pilot_stage}.sqlite3"
    if database.is_symlink():
        raise StopPilot("invalid_checkpoint_path")
    database.touch(mode=0o600, exist_ok=True)
    if database.stat().st_mode & 0o077:
        raise StopPilot("checkpoint_permissions")
    job = digest([ARM, approval.pilot_stage])
    with closing(sqlite3.connect(database)) as db:
        attach_quota(db, QUOTA_DATABASE)
        for schema in ("main", "quota"):
            if (db.execute(f"PRAGMA {schema}.integrity_check").fetchall() != [("ok",)]
                    or db.execute(f"PRAGMA {schema}.journal_mode").fetchone() != ("delete",)):
                raise StopPilot("checkpoint_integrity")
            db.execute(f"PRAGMA {schema}.synchronous=FULL")
        ledger = Ledger(db, CEILING, 60 / approval.rpm, approval.quota, approval=approval)
        with db:
            db.execute("BEGIN IMMEDIATE")
            # One run per explicit checkpoint. A restart or repeat submission cannot refill the budget.
            if db.execute("SELECT 1 FROM approval LIMIT 1").fetchone():
                raise StopPilot("patient_demo_already_claimed")
            db.execute("INSERT INTO approval VALUES (?)", (approval_hash,))
            db.execute("INSERT INTO jobs VALUES (?, 'pending', NULL)", (job,))
        ledger.claim(job, CEILING)
        transport = GeminiTransport(settings.api_key, guarded=True)
        dispatch = ledger.wrap(job, CEILING, transport)

        def once(request):
            if db.execute("SELECT 1 FROM requests WHERE job=? AND stage=?", (job, request.stage)).fetchone():
                raise StopPilot("repeated_logical_stage")
            return dispatch(request)

        try:
            yield once, job
        except Exception:
            ledger.stop(job, ARM, approval.pilot_stage, "patient_workflow_stopped")
            raise
        else:
            with db:
                db.execute("UPDATE jobs SET status='recorded' WHERE id=? AND status='running'", (job,))
        finally:
            transport.close()


def run_approved(intake, settings, approval, approval_hash, directory, *, execution_id, runner):
    case = intake.case_text()
    validate_patient_approval(approval, case, directory)
    if (settings.max_attempts != 1 or settings.run_budget > 180 or settings.request_timeout > 60
            or settings.planner_model != PILOT_MODEL or settings.model_for("Cardiology") != PILOT_MODEL):
        raise ValueError("Synthetic assessment model settings are outside policy.")
    with snapshot(directory, approval.assets) as evidence:
        retrieval = RetrievalConfig(mode="hybrid", corpus_path=evidence.text)
        graph = GraphConfig(evidence.graph, clinical_ranking=True)
        evidence.validate(retrieval, graph)
        with authorized_invoker(approval, approval_hash, settings) as (invoker, job):
            return runner(case, case_id=job, execution_id=execution_id, settings=settings, invoker=invoker,
                          retrieval=retrieval, knowledge_graph=graph, consensus=ConsensusConfig(mode="adaptive"),
                          critic=CriticConfig(mode="refine"), report=True, guarded_provider=True,
                          require_cardiology=chest_and_breathing(case), live_evidence=evidence)


def prompt_bindings():
    from app import prompts
    from app.consensus.schemas import Reconsideration, SynthesisDraft
    from app.consensus.workflow import DEBATE_PROMPT, SYNTHESIS_PROMPT
    from app.critic.schemas import AnswerBatch, Comparison, EditBatch, Recheck
    from app.critic.workflow import ANSWER_PROMPT, COMPARE_PROMPT, REFINE_PROMPT, RECHECK_PROMPT
    from app.schemas import EvidenceSpecialistOutput, RoutedPlannerOutput

    templates = {
        "planner": (prompts.PLANNER_PROMPT, RoutedPlannerOutput),
        "consensus": (SYNTHESIS_PROMPT, SynthesisDraft),
        "critic_answer": (ANSWER_PROMPT, AnswerBatch),
        "critic_compare": (COMPARE_PROMPT, Comparison),
        "critic_refine_1": (REFINE_PROMPT, EditBatch),
        "critic_recheck_1": (RECHECK_PROMPT, Recheck),
    }
    for role, name in {"Pulmonology": "PULMONOLOGY", "Cardiology": "CARDIOLOGY", "Neurology": "NEUROLOGY",
                       "Gastroenterology": "GASTROENTEROLOGY", "GeneralMedicine": "GENERAL_MEDICINE"}.items():
        template = getattr(prompts, name + "_PROMPT") + prompts.RAG_EVIDENCE_PROMPT + prompts.GRAPH_EVIDENCE_PROMPT
        templates[role] = (template, EvidenceSpecialistOutput)
        templates[f"debate_1_{role}"] = (DEBATE_PROMPT, Reconsideration)
    return [
            {"arm": ARM, "stage": stage, "template": sha256(template.encode()).hexdigest(),
             "schema_sha256": sha256(json.dumps(schema.model_json_schema(), sort_keys=True,
                                                            separators=(",", ":")).encode()).hexdigest()}
            for stage, (template, schema) in sorted(templates.items())
        ]


def proposal(intake_path, corpus_path, graph_path):
    """Render a legacy, non-executable proposal for earlier records."""
    from app.report.patient import PatientIntake

    intake = PatientIntake.model_validate(strict_json(intake_path.read_bytes()))
    case_hash = sha256(intake.case_text().encode()).hexdigest()
    return {
        "record_status": "proposal_only",
        "kind": "patient-demo-v1", "origin": GEMINI_API_ORIGIN, "model": PILOT_MODEL,
        "sdk_versions": sdk_versions(), "source_sha256": source_fingerprint(),
        "protocol_sha256": digest(PROFILES["advanced-research"].model_dump(mode="json")),
        "assets": assets_for(corpus_path, graph_path), "dataset_sha256": case_hash,
        "schedule": [[ARM, ARM]], "case_hashes": {ARM: case_hash}, "prompt_bindings": prompt_bindings(),
    }


if __name__ == "__main__":
    from argparse import ArgumentParser
    from json import dumps

    parser = ArgumentParser(description="Offline hash proposal for one synthetic patient assessment")
    parser.add_argument("intake", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    print(dumps(proposal(args.intake, args.corpus, args.graph), indent=2, sort_keys=True))
