"""One approved synthetic assessment using the shared guarded Gemini ledger."""

from contextlib import contextmanager, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from time import time

from app.api.schemas import PROFILES
from app.gemini import GEMINI_API_ORIGIN, GeminiTransport, sdk_versions
from evaluation.live_pilot import Ledger
from evaluation.phase9 import digest
from evaluation.pilot_quota import MAX_RPM, PILOT_DIRECTORY, PILOT_MODEL, QUOTA_DATABASE, attach_quota, quota_snapshot
from evaluation.stage_b_policy import Approval, StopPilot, strict_json

CEILING = 13  # Planner + five specialists + two debate turns + synthesis + four Critic operations.
ARM = "patient-demo"
ROOT = Path(__file__).resolve().parents[2]


def source_fingerprint():
    paths = sorted((*ROOT.glob("app/**/*.py"), *ROOT.glob("evaluation/**/*.py")))
    return digest({str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in paths})


def load_approval(case, assets):
    approval_file = os.environ.get("MEDAGENTX_PATIENT_APPROVAL")
    expected = os.environ.get("MEDAGENTX_PATIENT_APPROVAL_SHA256")
    if not approval_file or not expected:
        raise ValueError("Synthetic assessment authorization is absent.")
    raw = Path(approval_file).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Synthetic assessment authorization fingerprint mismatch.")
    approval = Approval.model_validate(strict_json(raw))
    if (
        approval.kind != "patient-demo-v1" or approval.origin != GEMINI_API_ORIGIN
        or approval.model != PILOT_MODEL or approval.sdk_versions != sdk_versions()
        or approval.source_sha256 != source_fingerprint()
        or approval.protocol_sha256 != digest(PROFILES["advanced-research"].model_dump(mode="json"))
        or approval.dataset_sha256 != sha256(case.encode()).hexdigest()
        or approval.schedule != [[ARM, ARM]] or not approval.approved_revisions or not approval.prompt_bindings
        or approval.case_hashes != {ARM: sha256(case.encode()).hexdigest()} or approval.assets != assets
        or not approval.other_traffic_paused or not 0 <= time() - approval.verified_at_epoch <= 900
        or approval.rpm > MAX_RPM or approval.limits.input_tpm > 250_000
        or approval.quota != quota_snapshot(approval.quota.get("project_requests_used"), CEILING)
        or not all(value.strip() for value in (approval.rights_review, approval.pricing_review,
                                               approval.provider_bounds_review, approval.limits.currency))
    ):
        raise ValueError("Synthetic assessment authorization is invalid or expired.")
    return approval, expected


def assets_for(text_path, graph_path):
    return {"text_corpus": sha256(text_path.read_bytes()).hexdigest(),
            "graph_artifact": sha256(graph_path.read_bytes()).hexdigest()}


@contextmanager
def authorized_invoker(approval, approval_hash, settings):
    directory = PILOT_DIRECTORY / "patient-demo"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    database = directory / "requests.sqlite3"
    database.touch(mode=0o600, exist_ok=True)
    job = digest([ARM, ARM])
    with closing(sqlite3.connect(database)) as db:
        attach_quota(db, QUOTA_DATABASE)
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
        try:
            yield ledger.wrap(job, CEILING, transport), job
        except Exception:
            ledger.stop(job, ARM, ARM, "patient_workflow_stopped")
            raise
        else:
            with db:
                db.execute("UPDATE jobs SET status='recorded' WHERE id=? AND status='running'", (job,))
        finally:
            transport.close()


def proposal(intake_path, corpus_path, graph_path):
    """Generate hash metadata for review without checking credentials or enabling live execution."""
    from app import prompts
    from app.consensus.schemas import Reconsideration, SynthesisDraft
    from app.consensus.workflow import DEBATE_PROMPT, SYNTHESIS_PROMPT
    from app.critic.schemas import AnswerBatch, Comparison, EditBatch, Recheck
    from app.critic.workflow import ANSWER_PROMPT, COMPARE_PROMPT, REFINE_PROMPT, RECHECK_PROMPT
    from app.report.patient import PatientIntake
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
    intake = PatientIntake.model_validate(strict_json(intake_path.read_bytes()))
    case_hash = sha256(intake.case_text().encode()).hexdigest()
    return {
        "record_status": "proposal_only",
        "kind": "patient-demo-v1", "origin": GEMINI_API_ORIGIN, "model": PILOT_MODEL,
        "sdk_versions": sdk_versions(), "source_sha256": source_fingerprint(),
        "protocol_sha256": digest(PROFILES["advanced-research"].model_dump(mode="json")),
        "assets": assets_for(corpus_path, graph_path), "dataset_sha256": case_hash,
        "schedule": [[ARM, ARM]], "case_hashes": {ARM: case_hash},
        "prompt_bindings": [
            {"arm": ARM, "stage": stage, "template": sha256(template.encode()).hexdigest(),
             "schema_sha256": sha256(json.dumps(schema.model_json_schema(), sort_keys=True,
                                                            separators=(",", ":")).encode()).hexdigest()}
            for stage, (template, schema) in sorted(templates.items())
        ],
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
