import re

from langchain_core.exceptions import OutputParserException

from ..config import ConfigurationError
from ..gemini import ERROR_MESSAGES
from ..local_wire import COMPACT_SPECIALIST_PROMPT, CompactSpecialistOutput
from ..local_constraints import specialist_schema
from ..prompts import GRAPH_EVIDENCE_PROMPT, RAG_EVIDENCE_PROMPT
from ..schemas import EvidenceSpecialistOutput, LocalEvidenceSpecialistOutput, SpecialistOutput
from ..state import PlannerState, RunContext, valid_case

EVIDENCE_ID_PATTERN = re.compile(r"\b(?:ev|kg)-[a-f0-9]{24}\b")


def validate_assessment(output, specialist, allowed_ids, evidence_stages):
    if isinstance(output, CompactSpecialistOutput):
        try:
            output = output.canonical()
        except ValueError as error:
            raise OutputParserException("Compact specialist response could not be mapped.") from error
    if output.specialist != specialist:
        raise OutputParserException("The response identifies a different specialist.")
    if isinstance(output, EvidenceSpecialistOutput):
        cited = output.cited_evidence_ids() | set(EVIDENCE_ID_PATTERN.findall(output.model_dump_json()))
        invalid = cited - allowed_ids
        if invalid:
            namespaces = {identifier.partition("-")[0] for identifier in invalid} & evidence_stages.keys()
            for namespace, stage in evidence_stages.items():
                if not namespaces or namespace in namespaces:
                    stage["citation_status"] = "invalid_citation"
            raise OutputParserException("The response cites evidence absent from its context.")
    return output


LOCAL_DIFFERENTIAL_PROMPT = """
Use concise narrative and structured fields consistently. Put each proposed explanation
in possible_conditions only as a provisional possibility. Set differential_status to
evidence_supported only if there is a scoped evidence-supported statement for a
possibility. Use exactly the same wording in possible_conditions and the cited
statement for supported possibilities. Use tentative for clinical uncertainty, and insufficient if no defensible
differential can be offered. For insufficient use empty possible_conditions and
evidence_supported_conditions, explain the uncertainty, and identify missing information.
Populate supporting_findings only with recorded observations and preserve negation.
Graph direction describes a general association. Omit irrelevant or weak graph citations,
and never convert a symptom association into a patient diagnosis. Retain relevant risk
and missing information. Do not invent observations.
"""


def assess_specialty(state: PlannerState, specialist: str, template: str, run: RunContext | None) -> dict:
    plan = state.get("planner_output")
    if plan is None:
        if run is None:
            return {"errors": [*state.get("errors", []), f"{specialist}: Planner output is unavailable."]}
        run.record(specialist, "skipped", "planner_failed")
        return {}
    if specialist not in plan.selected_specialists:
        if run is not None:
            run.record(specialist, "skipped", "not_selected")
        return {}

    standalone = run is None
    if run is None:
        run = RunContext()

    allowed_ids = set()
    evidence_stages = {}

    def check_output(output: SpecialistOutput | CompactSpecialistOutput) -> None:
        validate_assessment(output, specialist, allowed_ids, evidence_stages)

    update = {}
    output = None
    try:
        if not valid_case(state.get("patient_case")):
            run.record(specialist, "failed", "invalid_input")
            error = ERROR_MESSAGES["invalid_input"]
        else:
            try:
                calls = run.prepare()
            except ConfigurationError as exc:
                run.record(specialist, "failed", "configuration")
                error = str(exc)
            else:
                tasks = plan.tasks_for(specialist)
                fields = {
                    "patient_case": state["patient_case"],
                    "case_summary": plan.case_summary,
                    "reasoning_tasks": "\n".join(f"- {task}" for task in tasks),
                    "routing_rationale": plan.routing_rationale,
                }
                schema = SpecialistOutput
                if run.retrieval is not None:
                    evidence = run.retrieval.retrieve(
                        state["patient_case"], tasks, specialist,
                        clock=run.clock, run_deadline=calls.deadline,
                    )
                    stage = run.retrieval.stages[specialist]
                    evidence_stages["ev"] = stage
                    allowed_ids.update(stage["retrieved_evidence_ids"])
                    fields.update(evidence_status=evidence.status, evidence_json=evidence.payload)
                    template += RAG_EVIDENCE_PROMPT
                    schema = EvidenceSpecialistOutput
                if run.knowledge_graph is not None:
                    evidence = run.knowledge_graph.retrieve(
                        state["patient_case"], tasks, specialist, clock=run.clock, run_deadline=calls.deadline,
                    )
                    stage = run.knowledge_graph.stages[specialist]
                    evidence_stages["kg"] = stage
                    allowed_ids.update(stage["retrieved_evidence_ids"])
                    fields.update(graph_status=evidence.status, graph_json=evidence.payload)
                    template += GRAPH_EVIDENCE_PROMPT
                    schema = EvidenceSpecialistOutput
                if run.compact_local:
                    schema = specialist_schema(specialist, allowed_ids) if run.local_constraints else CompactSpecialistOutput
                    template += COMPACT_SPECIALIST_PROMPT
                elif run.optimize_local:
                    schema = LocalEvidenceSpecialistOutput
                    template += LOCAL_DIFFERENTIAL_PROMPT
                prompt = template.format(**fields)
                output, reason = calls.invoke(specialist, prompt, template, schema, check_output)
                error = ERROR_MESSAGES[reason] if reason else None
                if isinstance(output, CompactSpecialistOutput):
                    output = output.canonical()
                if isinstance(output, LocalEvidenceSpecialistOutput):
                    calls.stages[specialist]["differential_status"] = output.differential_status
                if isinstance(output, EvidenceSpecialistOutput):
                    all_cited = output.cited_evidence_ids()
                    for namespace, stage in evidence_stages.items():
                        cited = sorted(all_cited.intersection(stage["retrieved_evidence_ids"]))
                        stage["cited_evidence_ids"] = cited
                        stage["citation_status"] = "valid_ids" if cited else "no_citations"
                        qualifier = " graph" if namespace == "kg" else ""
                        if namespace == "ev" and len(evidence_stages) > 1:
                            qualifier = " text"
                        if stage["status"] != "available":
                            output.limitations.append(f"No usable{qualifier} evidence was retrieved for this assessment.")
                        elif not cited:
                            output.limitations.append(f"No retrieved{qualifier} references were cited for this assessment.")
        if output is not None:
            update["specialist_outputs"] = {**state.get("specialist_outputs", {}), specialist: output}
        if error is not None:
            update["errors"] = [*state.get("errors", []), f"{specialist}: {error}"]
        if standalone:
            update["metadata"] = run.metadata("complete" if output is not None else "failed", plan)
        return update
    finally:
        if standalone:
            run.close()
