"""Run a controlled deterministic review with synthetic case 002 and mocked inputs."""

from app.consensus.demo import run_case_demo

from .schemas import CriticConfig


def main():
    result = run_case_demo(critic=CriticConfig(mode="deterministic"))
    print(result["critic_output"].model_dump_json(indent=2))
    return int(result["critic_output"].status != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
