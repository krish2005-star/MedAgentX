"""Benchmark-only routing paths over existing reasoning and reporting stages."""

from langgraph.runtime import Runtime
from langsmith import tracing_context

from app.consensus.workflow import consensus_agent
from app.critic.workflow import critic_agent
from app.planner import planner_agent
from app.prompts import GENERAL_MEDICINE_PROMPT
from app.registry import SPECIALIST_REGISTRY
from app.report.workflow import report_agent
from app.schemas import RoutedPlannerOutput
from app.specialists._shared import assess_specialty
from app.specialists.cardiology import cardiology_agent
from app.specialists.gastroenterology import gastroenterology_agent
from app.specialists.general_medicine import general_medicine_agent
from app.specialists.neurology import neurology_agent
from app.specialists.pulmonology import pulmonology_agent
from app.state import RunContext, initial_state, valid_case, workflow_status

PANEL = ("Pulmonology", "Cardiology", "Neurology", "Gastroenterology", "GeneralMedicine")
FIXED_SIZE = 3
NODES = (pulmonology_agent, cardiology_agent, neurology_agent, gastroenterology_agent, general_medicine_agent)
TASK = "Review the supplied case, preserve uncertainty and identify information gaps within your role."


def plan_for(roles, *, complexity):
    return RoutedPlannerOutput(
        case_summary="See the original case description.",
        complexity=complexity, selected_specialists=list(roles), requires_multi_specialist=len(roles)>1,
        routing_rationale="The benchmark uses a standard task and case context for every selected role.",
        specialist_tasks=[{"specialist": role, "tasks": [TASK]} for role in roles],
    )


def execute(case, *, routing, invoker, live=False, **options):
    """Single arms call one generalist stage; fixed arms bypass the planner model."""
    if not valid_case(case) or set(PANEL) != SPECIALIST_REGISTRY.keys():
        raise ValueError("Invalid benchmark case or panel.")
    run = RunContext(invoker=invoker, report=True, **options)
    run.mocked = not live
    runtime = Runtime(context=run)
    state = initial_state(case)
    with tracing_context(enabled=False):
        try:
            if routing == "adaptive":
                state.update(planner_agent(state, runtime))
                routed = state["planner_output"]
                if routed is not None:
                    state["planner_output"] = plan_for(routed.selected_specialists, complexity=routed.complexity)
            else:
                roles = {"single": ("GeneralMedicine",), "fixed_all": PANEL,
                         "fixed_size": PANEL[:FIXED_SIZE]}[routing]
                # Complexity here is schema capacity, not a predicted clinical label.
                state["planner_output"] = plan_for(roles, complexity="LOW" if len(roles)==1 else "HIGH")
                run.record("planner", "skipped", "not_selected")
            if routing == "single":
                state.update(assess_specialty(state, "GeneralMedicine", GENERAL_MEDICINE_PROMPT, run))
            else:
                for node in NODES:
                    state.update(node(state, runtime))
                state.update(consensus_agent(state, runtime))
                state.update(critic_agent(state, runtime))
            state.update(report_agent(state, runtime))
            state["metadata"] = run.metadata(workflow_status(state), state["planner_output"])
            return state
        finally:
            run.close()
