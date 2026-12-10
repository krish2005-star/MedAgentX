"""Manual Gemini planner smoke test for a bundled synthetic case."""

import sys

from app.main import load_sample_cases
from app.planner import planner_agent
from app.state import initial_state


def main() -> int:
    case = load_sample_cases()[0]
    print(f"Testing planner on {case['id']}")
    result = planner_agent(initial_state(case["patient_case"]))
    if result["planner_output"] is None:
        for error in result["errors"]:
            print(error, file=sys.stderr)
        return 1
    print(result["planner_output"].model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
