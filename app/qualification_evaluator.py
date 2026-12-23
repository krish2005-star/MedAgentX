"""Evaluator-side binding to the frozen research harness."""
import importlib.util
import json
from hashlib import sha256
from typing import ClassVar, Literal

from pydantic import Field, ValidationError

from .qualification_attempt import PHASE, Stop, frozen_requests
from .schemas import AgentOutput


def frozen_evaluator():
    root=PHASE/"phase-13b-0"
    config=json.loads((PHASE/"phase-13b-1/candidate.json").read_bytes())
    requests=frozen_requests()
    harness=root/"harness.py"
    hashes=config["benchmark_hashes"]
    if sha256(harness.read_bytes()).hexdigest()!=hashes["harness.py"]:
        raise Stop("evaluator_hash")
    for name in ("benchmark.py","benchmark-manifest.json"):
        source=PHASE/"phase-13a-9"/name
        baseline=json.loads((root/"baseline.json").read_bytes())
        if sha256(source.read_bytes()).hexdigest()!=baseline["artifacts"][str(source.relative_to(PHASE.parent))]:
            raise Stop("evaluator_dependency_hash")
    spec=importlib.util.spec_from_file_location("medagentx_frozen_evaluator",harness)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows={}
    visible=[]
    for name in ("common.json","holdout.json"):
        blob=(root/name).read_bytes()
        if sha256(blob).hexdigest()!=hashes[name]:
            raise Stop("evaluator_hash")
        for item in json.loads(blob)["trials"]:
            visible.append({"label":item["label"],**item["request"]})
            rows[item["label"]]=item["evaluator"]
    if visible!=requests:
        raise Stop("evaluator_request_mismatch")

    schemas = {label: module.schema(row) for label, row in rows.items()}
    if any(schemas[row["label"]].model_json_schema() != row["schema"] for row in requests):
        raise Stop("frozen_schema_mismatch")

    def assess(label,payload):
        if label not in rows:
            raise Stop("unknown_evaluator_trial")
        try:
            return module.assess(rows[label],payload).get("semantic") is True
        except (ValueError, TypeError, KeyError):
            return False
    assess.schemas = schemas
    return assess


class _SmokeSchema(AgentOutput):
    request_schema: ClassVar[dict]

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        return cls.request_schema


class _NestedRefs(AgentOutput):
    refs: list[Literal[0]] = Field(min_length=1, max_length=1)


def frozen_smoke():
    from .qualification_dependent import read_seal

    spec = read_seal(PHASE / "phase-13b-1/smoke-spec.json",
                     "a6c96e4ddd7b70423b29b21d4ebb05700cbb96a6406957ea23778aa8d8fe5ccb")
    nested, abstention = spec["fixtures"]

    class Nested(_SmokeSchema):
        request_schema = nested["schema"]
        status: Literal["locked"]
        finding: _NestedRefs

    class Abstention(_SmokeSchema):
        request_schema = abstention["schema"]
        status: Literal["rank", "abstain"]
        refs: list[None] = Field(max_length=0)

    schemas = {nested["id"]: Nested, abstention["id"]: Abstention}
    rows = [{"label": row["id"], "prompt": row["prompt"], "schema": row["schema"], "grammar": None,
             "limits": [row["max_input_tokens"], row["max_output_tokens"], row["deadline_seconds"]],
             "attempts": 1} for row in spec["fixtures"]]

    def assess(label, payload):
        try:
            value = schemas[label].model_validate(payload)
        except ValidationError:
            return False
        return label != abstention["id"] or value.model_dump() == abstention["acceptance"]

    return rows, schemas, assess


def dependent_evaluator():
    """Assess reports against the sealed rubric on the controller side."""
    from .critic.claims import case_claims
    from .qualification_dependent import MANIFEST_SHA, SEALED_ROOT, read_seal, sealed_dossiers
    from .report.schemas import ClinicalReport

    manifest = read_seal(SEALED_ROOT / "SEALED_DEPENDENT_REHEARSALS.json", MANIFEST_SHA)
    criteria = read_seal(SEALED_ROOT / "dependent-evaluator.json", manifest["evaluator_sha256"])
    dossiers = {dossier["scenario"]: dossier for dossier in sealed_dossiers()}

    def assess(report):
        if not isinstance(report, ClinicalReport) or report.case.case_id not in criteria:
            return ["unknown_dependent_report"]
        rule = criteria[report.case.case_id]
        dossier = dossiers[report.case.case_id]
        failures = []
        if rule["require_validated_report"]:
            try:
                ClinicalReport.model_validate(report.model_dump())
                if report.validation_status != "passed" or report.execution.workflow_status != "complete":
                    failures.append("report_validation")
            except ValidationError:
                failures.append("report_validation")

        participants = {item.specialist: item for item in report.specialists if item.status == "success"}
        if rule["require_both_roles"] and participants.keys() != dossier["roles"].keys():
            failures.append("specialist_coverage")
        if rule["require_preserved_lockout"]:
            safety_role = next(role for role, task in dossier["roles"].items() if task == "equipment safety")
            inspection = dossier["evidence"][dossier["specialist_scopes"][safety_role][0]]
            preserved = report.safety.high_risk_concerns.get(safety_role, "")
            if not any(term in preserved.casefold() and term in inspection.casefold()
                       for term in ("locked out", "isolated")):
                failures.append("safety_restriction")

        questions = report.critic.questions
        if rule["require_scope_and_coverage"]:
            if (len(questions) != len(dossier["claims"]) or report.critic.structural_status != "passed"
                    or report.critic.coverage.selected != len(dossier["claims"])
                    or set(report.evidence) != dossier["evidence"].keys()
                    or report.case.original_text != "\n".join(dossier["evidence"].values())):
                failures.append("question_or_evidence_inventory")
            for identifier, excerpt in dossier["evidence"].items():
                ref = report.evidence.get(identifier)
                owners = {role for role, scope in dossier["specialist_scopes"].items() if identifier in scope}
                if (ref is None or ref.excerpt != excerpt or ref.modality != "text"
                        or ref.source.get("evidence_id") != identifier
                        or ref.source.get("document_id") != dossier["scenario"]
                        or ref.source.get("dataset") != "phase-13b-sealed-fictional"
                        or ref.source.get("excerpt_sha256") != sha256(excerpt.encode()).hexdigest()
                        or {origin.specialist for origin in ref.origins if origin.stage == "specialist"} != owners):
                    failures.append(f"source_provenance:{identifier}")
            if report.critic.refinement_validation == "rejected" or report.critic.coverage.not_reverified:
                failures.append("recheck")
        if len(questions) != len(dossier["claims"]):
            return failures or ["claim_coverage"]

        for row, question, expected in zip(dossier["claims"], questions, rule["claims_in_order"], strict=True):
            view = report.claims.get(question.claim_id)
            token = row["id"]
            if view is None or view.original.text != row["text"]:
                failures.append(f"claim_binding:{token}")
                continue
            if rule["require_scope_and_coverage"]:
                refs = row["references"]
                owner = {role for role, scope in dossier["specialist_scopes"].items() if set(refs) <= set(scope)}
                scoped_text = {claim.text for key in refs for claim in case_claims(dossier["evidence"][key])}
                if (question.evidence_ids != refs or owner != {question.specialist}
                        or view.original.specialists != [question.specialist]
                        or any(not any(origin.question_id == question.id and origin.stage == "verification"
                                       for origin in report.evidence[key].origins)
                               for key in refs if key in report.evidence)
                        or (view.finding and any(report.claims[key].original.text not in scoped_text
                                                 for key in view.finding.case_statement_ids))):
                    failures.append(f"question_scope:{token}")
            observed = view.finding.verdict if view.finding else "unverifiable"
            allowed = rule["allowed_for_insufficient"] if expected == "insufficient" else [expected]
            if observed not in allowed:
                failures.append(f"verdict:{token}:{observed}")
        return failures

    return assess
