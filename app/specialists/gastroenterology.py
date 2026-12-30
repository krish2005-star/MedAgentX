from langgraph.runtime import Runtime

from ..prompts import GASTROENTEROLOGY_PROMPT
from ..state import PlannerState, RunContext
from ._shared import assess_specialty


def gastroenterology_agent(state: PlannerState, runtime: Runtime[RunContext] | None = None, **options) -> dict:
    run = runtime.context if runtime is not None else None
    return assess_specialty(state, "Gastroenterology", GASTROENTEROLOGY_PROMPT, run, **options)
