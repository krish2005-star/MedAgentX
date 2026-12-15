from langgraph.runtime import Runtime

from .config import ConfigurationError
from .gemini import ERROR_MESSAGES
from .prompts import PLANNER_PROMPT
from .schemas import RoutedPlannerOutput
from .state import PlannerState, RunContext, initial_state, valid_case


def planner_agent(state: PlannerState, runtime: Runtime[RunContext] | None = None) -> PlannerState:
    workflow = runtime.context if runtime is not None else None
    run = workflow if workflow is not None else RunContext()
    case = state.get("patient_case")
    result = {**initial_state(case if isinstance(case, str) else ""), **state, "planner_output": None}
    errors = list(result["errors"])
    try:
        if not valid_case(case):
            run.record("planner", "failed", "invalid_input")
            errors.append(f"Planner: {ERROR_MESSAGES['invalid_input']}")
        else:
            try:
                calls = run.prepare()
            except ConfigurationError as exc:
                run.record("planner", "failed", "configuration")
                errors.append(f"Planner: {exc}")
            else:
                prompt = PLANNER_PROMPT.format(patient_case=case)
                output, reason = calls.invoke("planner", prompt, PLANNER_PROMPT, RoutedPlannerOutput)
                if output is not None and run.require_cardiology and "Cardiology" not in output.selected_specialists:
                    amended = output.model_dump()
                    amended["selected_specialists"].append("Cardiology")
                    amended["specialist_tasks"].append({
                        "specialist": "Cardiology",
                        "tasks": ["Assess reported chest and breathing symptoms for cardiac concerns, "
                                  "and identify missing information and urgent warning signs."],
                    })
                    amended["requires_multi_specialist"] = True
                    amended["complexity"] = "MEDIUM" if len(amended["selected_specialists"]) == 2 else "HIGH"
                    amended["routing_rationale"] += " Cardiology was added by the patient intake safety policy."
                    output = RoutedPlannerOutput.model_validate(amended)
                result["planner_output"] = output
                if output is None and reason is None:
                    reason = calls.stages["planner"]["reason"]
                if reason:
                    errors.append(f"Planner: {ERROR_MESSAGES[reason]}")
        result["errors"] = errors
        if workflow is None:
            status = "complete" if result["planner_output"] is not None else "failed"
            result["metadata"] = run.metadata(status, result["planner_output"])
        return result
    finally:
        if workflow is None:
            run.close()
