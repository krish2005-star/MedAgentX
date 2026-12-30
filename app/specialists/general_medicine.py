from langgraph.runtime import Runtime

from ..prompts import GENERAL_MEDICINE_PROMPT
from ..state import PlannerState, RunContext
from ._shared import assess_specialty


def general_medicine_agent(state: PlannerState, runtime: Runtime[RunContext] | None = None, **options) -> dict:
    run = runtime.context if runtime is not None else None
    return assess_specialty(state, "GeneralMedicine", GENERAL_MEDICINE_PROMPT, run, **options)
