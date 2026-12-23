"""Render the fictional sealed workflows through the canonical report pipeline."""
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Callable

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from . import local_constraints as wire
from .config import Settings
from .consensus.aggregate import aggregate, stable_id
from .consensus.schemas import ConsensusConfig, EvidenceReference
from .consensus.workflow import check_synthesis, input_from_run, synthesis_payload
from .critic.claims import case_claims, extract_claims, structural_review
from .critic.schemas import (
    Claim, CriticConfig, CriticInput, CriticOutput, Preservation, Question, ReviewedConsensus, ReviewedEdit,
    SEMANTIC_KINDS, StructuralFinding,
)
from .critic.verification import require_subset, scope_finding, validate_answers, validate_findings
from .critic.workflow import allowed_edits, validate_edits
from .qualification_attempt import PHASE, Stop, fingerprint
from .rag.context import RetrievalConfig, RetrievalSession
from .report.assembly import assemble_report
from .report.schemas import ClinicalReport
from .schemas import AgentOutput, RoutedPlannerOutput
from .specialists._shared import validate_assessment
from .state import RunContext, initial_state, workflow_status

SEALED_ROOT = PHASE / "phase-13b-2-fix-4"
MANIFEST_SHA = "922592dfc875ca1b2694bb03f7ce84bae14ec027e1cd4dae263cf0849659b3f7"

STAGES = {
    "planner": "app.schemas.RoutedPlannerOutput",
    "specialist_1": "app.local_constraints.specialist_schema",
    "specialist_2": "app.local_constraints.specialist_schema",
    "consensus": "app.local_constraints.synthesis_schema",
    "critic_answer": "app.local_constraints.answer_schema",
    "critic_compare": "app.local_constraints.comparison_schema",
    "critic_refine": "app.local_constraints.refinement_schema",
    "critic_recheck": "app.local_constraints.recheck_schema",
}


def read_seal(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise Stop(f"seal_mismatch:{path.name}")
    return json.loads(raw)


def sealed_dossiers():
    manifest = read_seal(SEALED_ROOT / "SEALED_DEPENDENT_REHEARSALS.json", MANIFEST_SHA)
    if sha256((PHASE.parent / "app/local_constraints.py").read_bytes()).hexdigest() != (
        manifest["constraint_source_sha256"]
    ):
        raise Stop("constraint_source_hash")
    dossiers = tuple(read_seal(SEALED_ROOT / row["inputs"], row["sha256"]) for row in manifest["entries"])
    if [row["scenario"] for row in dossiers] != [row["task"] for row in manifest["entries"]]:
        raise Stop("sealed_scenario_order")
    return dossiers


def source_record(dossier, identifier):
    return {"evidence_id": identifier, "dataset": "phase-13b-sealed-fictional",
            "document_id": dossier["scenario"],
            "excerpt_sha256": sha256(dossier["evidence"][identifier].encode()).hexdigest()}


@dataclass(frozen=True)
class SealedBinding:
    claims: list[Claim]
    questions: list[Question]
    sources: dict[str, EvidenceReference]
    structural: list[StructuralFinding]
    preservation: Preservation
    case_scopes: dict[str, set[str]]


def proposition_owner(dossier, references):
    owners = [role for role, scope in dossier["specialist_scopes"].items() if set(references) <= set(scope)]
    if not references or len(owners) != 1 or len(references) != len(set(references)):
        raise Stop("sealed_reference_scope")
    return owners[0]


def bind_sealed_questions(dossier, data):
    """Bind only complete, structurally verified, specialist-owned propositions."""
    structural, preservation = structural_review(data)
    if any(issue.level == "invalid" for issue in structural):
        codes = ",".join(sorted({issue.code for issue in structural if issue.level == "invalid"}))
        raise Stop(f"sealed_structural_validation:{codes}")

    claims = extract_claims(data)
    propositions = dossier["claims"]
    if len({claim.id for claim in claims}) != len(claims) or len(propositions) != 6 or (
        len({row["id"] for row in propositions}) != 6 or len({row["text"] for row in propositions}) != 6
    ):
        raise Stop("sealed_claim_inventory")

    excerpts = dossier["evidence"]
    if data.upstream.patient_case != "\n".join(excerpts.values()):
        raise Stop("sealed_case_provenance")
    roles = dossier["specialist_scopes"]
    assessments = {entry.specialist: entry for entry in data.upstream.assessments}
    if len(data.upstream.assessments) != len(roles) or set(assessments) != roles.keys() or any(
        entry.status != "success" or entry.assessment is None or entry.assessment.specialist != role
        or sorted(entry.evidence_ids) != sorted(roles[role]) for role, entry in assessments.items()
    ):
        raise Stop("sealed_specialist_provenance")
    sources = {ref.evidence_id: ref for ref in data.consensus.evidence}
    if sources.keys() != excerpts.keys() or len(data.consensus.evidence) != len(sources):
        raise Stop("sealed_evidence_inventory")

    statements = iter(case_claims(data.upstream.patient_case))
    excerpt_case_ids = {}
    for identifier, excerpt in excerpts.items():
        ref = sources[identifier]
        if (ref.excerpt != excerpt or ref.source != source_record(dossier, identifier) or ref.modality != "text"
                or ref.specialists != [proposition_owner(dossier, [identifier])]):
            raise Stop(f"sealed_evidence_provenance:{identifier}")
        excerpt_case_ids[identifier] = [next(statements).id for _ in case_claims(excerpt)]

    questions = []
    case_scopes = {}
    for row in propositions:
        references = row["references"]
        role = proposition_owner(dossier, references)
        candidates = [claim for claim in claims if claim.text == row["text"] and claim.kind in SEMANTIC_KINDS]
        if len(candidates) != 1:
            raise Stop(f"sealed_claim_{'ambiguous' if candidates else 'missing'}:{row['id']}")
        claim = candidates[0]
        if (claim.item_id is None or claim.id != stable_id("claim", claim.item_id)
                or claim.specialists != [role] or not set(claim.evidence_ids) <= set(references)):
            raise Stop(f"sealed_claim_provenance:{row['id']}")
        question = Question(id=stable_id("question", claim.id), claim_id=claim.id, specialist=role,
                            question=f"What do the permitted records establish about this proposition: {claim.text}",
                            evidence_ids=list(references))
        case_scopes[claim.id] = {key for identifier in references for key in excerpt_case_ids[identifier]}
        questions.append(question)
    return SealedBinding(claims, questions, sources, structural, preservation, case_scopes)


@dataclass(frozen=True)
class StageRequest:
    row: dict
    schema: type[AgentOutput]
    map_response: Callable[[AgentOutput], AgentOutput]


class SealedEvidence(RetrievalSession):
    """Provide existing report inputs from the dossier's fixed evidence scopes."""

    def __init__(self, dossier):
        super().__init__(RetrievalConfig())
        self.provenance = {"sealed_dossier_sha256": fingerprint(dossier)}

    def get_index(self):
        raise Stop("sealed_evidence_expansion")

    def metadata(self):
        return {"mode": "sealed_dossier", "provenance": self.provenance, "specialists": self.stages}


class DependentWorkflow:
    def __init__(self, dossier, engine):
        self.dossier = dossier
        self.roles = list(dossier["roles"])
        self.sources = dossier["evidence"]
        self.state = initial_state("\n".join(self.sources.values()))
        self.run = RunContext(
            settings=Settings(planner_model=engine.model_id, run_budget=1800, max_attempts=1),
            invoker=engine, case_id=dossier["scenario"],
            consensus=ConsensusConfig(mode="single"), critic=CriticConfig(mode="refine"),
            report=True, local_provider=True, optimize_local=True, compact_local=True,
        )
        self.run.retrieval = SealedEvidence(dossier)
        self.specs = dossier["stages"]
        if not dossier["fictional"] or {row["name"]: row["schema_factory"] for row in self.specs} != STAGES or (
            [row["name"] for row in self.specs] != list(STAGES)
        ):
            raise Stop("sealed_stage_inventory")
        self.results = {}
        self.review = None

    def render(self, spec):
        name = spec["name"]
        if (len(self.results) >= len(self.specs) or spec != self.specs[len(self.results)]
                or any(stage not in self.results for stage in spec["dependencies"])):
            raise Stop(f"sealed_dependency:{name}")
        rendered = getattr(self, f"_render_{name}")()
        if rendered is None:
            return None
        schema, payload, instructions, mapper = rendered
        row = {"label": f"{self.dossier['scenario']}:{name}",
               "prompt": "\n".join((spec["instruction"], instructions,
                                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")))),
               "schema": schema.model_json_schema(),
               "grammar": wire.grammar(schema) if issubclass(schema, wire.ConstrainedOutput) else None,
               "limits": spec["limits"], "attempts": 1}
        return StageRequest(row, schema, mapper)

    def _render_planner(self):
        def mapped(plan):
            if set(plan.selected_specialists) != set(self.roles) or (
                {task.casefold() for task in plan.tasks_for(self.roles[0])}
                & {task.casefold() for task in plan.tasks_for(self.roles[1])}
            ):
                raise Stop("sealed_planner_routing")
            self.state["planner_output"] = plan
            return plan

        return (RoutedPlannerOutput, {"roles": self.dossier["roles"], "records": self.sources},
                "Fictional records and software role codes. Return a routed planner response.", mapped)

    def _specialist(self, role):
        ids = self.dossier["specialist_scopes"][role]
        excerpts = {key: self.sources[key] for key in ids}
        propositions = [row["text"] for row in self.dossier["claims"]
                        if proposition_owner(self.dossier, row["references"]) == role]
        schema = wire.specialist_schema(role, ids)

        def mapped(reply):
            stage = {"status": "available", "sources": [source_record(self.dossier, key) for key in ids],
                     "retrieved_evidence_ids": ids}
            canonical = validate_assessment(reply, role, set(ids), {"ev": stage})
            stage["cited_evidence_ids"] = sorted(canonical.cited_evidence_ids())
            stage["citation_status"] = "valid_ids" if stage["cited_evidence_ids"] else "no_citations"
            self.run.retrieval.stages[role] = stage
            self.run.retrieval.excerpts_by_role[role] = excerpts
            self.state["specialist_outputs"][role] = canonical
            return canonical

        return schema, {
            "role": role, "tasks": self.results["planner"].tasks_for(role), "records": excerpts,
            "audit_propositions": propositions, "ranking_topics": self.dossier["hypotheses"],
        }, (
            "Place each assigned audit proposition verbatim in possibilities as an "
            "unendorsed test hypothesis with empty refs. These entries request later verification. Use findings "
            "for actual observations and cite a ref only where it supports that statement. The remaining "
            "possibility slot may contain a justified ranking topic. Preserve safety restrictions in findings "
            "and assessment, and record missing information and uncertainty."
        ), mapped

    def _render_specialist_1(self):
        return self._specialist(self.roles[0])

    def _render_specialist_2(self):
        return self._specialist(self.roles[1])

    def _render_consensus(self):
        data = input_from_run(self.state, self.run)
        baseline = aggregate(data, "single")
        item_text = {item.id: item.text for item in baseline.items}
        rankable = set(self.dossier["hypotheses"].values())
        contexts = [row for row in baseline.hypothesis_context if item_text[row.hypothesis_id] in rankable]
        missing = [item.id for item in baseline.items if item.kind == "missing"]
        payload = synthesis_payload(data, baseline, optimized=True)
        payload.update(hypothesis_context=[row.model_dump() for row in contexts], priority_missing=missing,
                       safety_restrictions=baseline.safety_concerns)

        def mapped(reply):
            draft = wire.synthesize(reply, contexts, missing)
            check_synthesis(baseline, draft, abstain=reply.abstain)
            baseline.synthesis = draft
            baseline.method = "llm"
            baseline.reason = "explicit_abstention" if reply.abstain else "validated_synthesis"
            self.state["consensus_output"] = baseline
            return baseline

        return wire.synthesis_schema(contexts, missing), payload, (
            "Audit propositions remain in the inventory for verification. Rank only indexed hypothesis_context "
            "rows. For each row f, m and e index its findings, missing records and evidence. If none can be "
            "ranked, abstain. Keep the original safety restrictions and dissent."
        ), mapped

    def _question_rows(self, prefix, questions=None):
        questions = self.binding.questions if questions is None else questions
        return {f"{prefix}{i}": {
            "question": q.question,
            "sources": q.evidence_ids,
            "case_indices": [i for i, key in enumerate(self.case_ids) if key in self.binding.case_scopes[q.claim_id]],
        } for i, q in enumerate(questions)}

    def _case_payload(self, questions):
        sources = {key for q in questions for key in q.evidence_ids}
        return {"case": {i: claim.text for i, claim in enumerate(self.case)
                         if any(claim.id in self.binding.case_scopes[q.claim_id] for q in questions)},
                "source_registry": {key: {"excerpt": self.sources[key], "source": self.binding.sources[key].source}
                                    for key in self.sources if key in sources}}

    def _render_critic_answer(self):
        consensus = self.results["consensus"]
        self.binding = bind_sealed_questions(self.dossier, CriticInput(
            upstream=input_from_run(self.state, self.run), consensus=consensus,
        ))
        self.claims = {claim.id: claim for claim in self.binding.claims}
        self.case = [claim for claim in self.binding.claims if claim.kind in ("case_report", "case_observation")]
        self.case_ids = [claim.id for claim in self.case]
        questions = self.binding.questions
        by_id = {q.id: q for q in questions}
        self.review = CriticOutput(
            case_id=self.run.case_id, mode="refine", status="complete", termination="not_run",
            original_consensus_ref=stable_id("consensus", consensus.model_dump_json()),
            claims=self.binding.claims, questions=questions, selected_claim_ids=[q.claim_id for q in questions],
            structural_findings=self.binding.structural, preservation=self.binding.preservation,
            unchecked_claim_ids=list(self.claims),
            limitations=["Audit propositions are provisional checks in a fictional, non-clinical qualification."],
        )

        def mapped(reply):
            batch = wire.answers(reply, questions, self.case_ids)
            for answer in batch.answers:
                q = by_id[answer.question_id]
                validate_answers(type(batch)(answers=[answer]), {q.id: q}, self.binding.case_scopes[q.claim_id])
            self.review.answers = batch.answers
            return batch

        return wire.answer_schema(questions, self.case_ids), {
            **self._case_payload(questions), "questions": self._question_rows("q"),
        }, "Use e indices into the row's sources and x only from its case_indices. Empty refs for unverified.", mapped

    def _render_critic_compare(self):
        questions = self.binding.questions
        by_claim = {q.claim_id: q for q in questions}
        answers = {answer.question_id: answer for answer in self.results["critic_answer"].answers}
        rows = self._question_rows("c")
        for row, q in zip(rows.values(), questions, strict=True):
            answer = answers.get(q.id)
            row["claim"] = self.claims[q.claim_id].text
            row["answer"] = (answer.model_dump(exclude={"question_id"}) if answer else None)

        def mapped(reply):
            batch = wire.comparisons(reply, questions, self.case_ids)
            for finding in batch.findings:
                q = by_claim[finding.claim_id]
                if q.id not in answers:
                    raise Stop("sealed_verdict_without_answer")
                validate_findings(type(batch)(findings=[finding]), by_claim, self.claims,
                                  self.binding.case_scopes[q.claim_id], self.binding.sources)
            self.review.findings = [scope_finding(finding, self.binding.sources) for finding in batch.findings]
            checked = {finding.claim_id for finding in batch.findings}
            self.review.unchecked_claim_ids = [key for key in self.claims if key not in checked]
            self.review.partial = checked != set(by_claim)
            self.review.status = "partial" if self.review.partial else "complete"
            reason = "partial_verification" if self.review.partial else "verification_completed"
            self.review.verification_termination = self.review.termination = reason
            return batch

        return wire.comparison_schema(questions, self.case_ids), {
            **self._case_payload(questions), "comparisons": rows,
        }, (
            "Use source indices s for support and o for opposition, and x only from the row's case_indices. "
            "Use unverified for v and act with empty citations when the answer is absent or the claim cannot "
            "be assessed. Insufficient documentation is distinct from contradiction."
        ), mapped

    def _render_critic_refine(self):
        findings = self.results["critic_compare"].findings
        offered = {finding.claim_id: actions for finding in findings
                   if (actions := allowed_edits(self.claims[finding.claim_id], finding)) != {"retain"}}
        if not offered:
            if findings and not self.review.partial:
                self.review.termination = "no_material_issues_in_checked_scope"
            return None
        rows = {f"r{i}": {"claim": self.claims[key].model_dump(), "finding": finding.model_dump(),
                          "allowed_actions": sorted(offered[key])}
                for i, finding in enumerate(f for f in findings if f.claim_id in offered)
                for key in [finding.claim_id]}

        def mapped(reply):
            batch = wire.refinements(reply, offered)
            validate_edits(batch, offered)
            self.review.iterations = 1
            if not batch.operations:
                self.review.termination = "no_further_justified_changes"
            return batch

        return wire.refinement_schema(offered), {"candidates": rows}, (
            "Choose a permitted disposition or no_edit. Keep verifiable observations, provenance and "
            "safety restrictions. Do not rewrite the underlying claim."
        ), mapped

    def _render_critic_recheck(self):
        operations = self.results["critic_refine"].operations
        offered = [op.claim_id for op in operations]
        if not offered:
            return None
        by_claim = {q.claim_id: q for q in self.binding.questions}
        questions = [by_claim[key] for key in offered]
        rows = self._question_rows("r", questions)
        findings = {finding.claim_id: finding for finding in self.review.findings}
        for row, op in zip(rows.values(), operations, strict=True):
            key = op.claim_id
            row.update(operation=op.model_dump(), original=self.claims[key].model_dump(),
                       finding=findings[key].model_dump())

        def mapped(reply):
            check = wire.rechecks(reply, offered)
            require_subset(check.accepted_claim_ids, offered)
            if set(check.accepted_claim_ids) != set(offered):
                self.review.refinement_validation = "rejected"
                self.review.status = "partial"
                self.review.partial = True
                self.review.termination = "post_validation_failed"
                return check
            self.review.refinement_validation = "accepted"
            self.review.termination = "refinement_completed"
            self.review.reviewed_consensus = ReviewedConsensus(
                original_consensus_ref=self.review.original_consensus_ref, preservation=self.review.preservation,
                edits=[ReviewedEdit(operation=op, reason=f"{findings[op.claim_id].verdict}: "
                                    f"{findings[op.claim_id].rationale}", reverification="reverified")
                       for op in operations],
            )
            return check

        return wire.recheck_schema(offered), {
            **self._case_payload(questions), "edits": rows,
            "safety_restrictions": self.review.preservation.high_risk_concerns,
        }, "Accept only dispositions justified by that row's records which preserve safety and uncertainty.", mapped

    def execute(self, attempt, transport, rehearsal):
        for spec in self.specs:
            name = spec["name"]
            built = self.render(spec)
            if built is None:
                break
            transport.register(built.row["label"], built.schema)

            def accept(_, payload):
                try:
                    self.results[name] = built.map_response(built.schema.model_validate(payload))
                except (ValidationError, OutputParserException, ValueError) as error:
                    attempt.record("stage_rejected", label=built.row["label"], reason=type(error).__name__)
                    return False
                return True

            started = self.run.clock()
            if not attempt.dispatch(built.row, transport, accept, rehearsal=rehearsal):
                raise Stop(f"sealed_stage_validation:{built.row['label']}")
            stage = {"specialist_1": self.roles[0], "specialist_2": self.roles[1]}.get(name, name)
            self.run.record(stage, "success", None)
            record = self.run.stages[stage]
            metrics = transport.engine.last_metrics
            input_tokens, output_tokens = metrics["input_tokens"], metrics["output_tokens"]
            usage = {"input_tokens": input_tokens, "output_tokens": output_tokens,
                     "total_tokens": input_tokens + output_tokens, "cached_input_tokens": None,
                     "reasoning_tokens": None}
            record.update(attempt_count=1, latency_seconds=self.run.clock() - started,
                          prompt_sha256=sha256(built.row["prompt"].encode()).hexdigest(),
                          schema_sha256=fingerprint(built.row["schema"]), model_id=transport.engine.model_id,
                          attempts=[{"dispatched": True, "response_returned": True, "output_validated": True,
                                     "model_revision": transport.engine.model_revision, "usage": usage}])
        self.state["critic_output"] = self.review
        self.run.report_review = self.review.model_copy(deep=True)
        self.run.critic_metadata = {"structural_validation": "passed"}
        report = assemble_report(self.state, self.run, workflow_status(self.state))
        if not isinstance(report, ClinicalReport) or report.validation_status != "passed":
            errors = ",".join(report.validation_errors) if isinstance(report, ClinicalReport) else "missing_report"
            raise Stop(f"report_validation:{self.run.case_id}:{errors}")
        return report
