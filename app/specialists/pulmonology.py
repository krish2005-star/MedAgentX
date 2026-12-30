from langgraph.runtime import Runtime

from ..prompts import PULMONOLOGY_PROMPT
from ..state import PlannerState, RunContext
from ._shared import assess_specialty


def pulmonology_agent(state: PlannerState, runtime: Runtime[RunContext] | None = None, **options) -> dict:
    run = runtime.context if runtime is not None else None
    return assess_specialty(state, "Pulmonology", PULMONOLOGY_PROMPT, run, **options)
